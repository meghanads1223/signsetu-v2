"""
Train the BiLSTM on INCLUDE + your own takes, and report accuracy separately for each.

Usage (project root, venv active):
  python backend\\scripts\\train_model_own.py --features hands
  python backend\\scripts\\train_model_own.py --features body
  python backend\\scripts\\train_model_own.py --features face

Outputs (tag = session_own for hands, session_own_body for body, session_own_face for face):
  backend/models/signsetu_bilstm_<tag>.pt
  docs/results/training_curves_<tag>.png, confusion_matrix_<tag>.png,
  docs/results/confusion_matrix_own_takes_<tag>.png, own_takes_report_<tag>.txt, metrics_<tag>.json
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_model import (  # noqa: E402
    BATCH,
    DROPOUT,
    HIDDEN,
    LAYERS,
    LR,
    MAX_EPOCHS,
    MODEL_DIR,
    PATIENCE,
    POS_SHIFT,
    RESULTS_DIR,
    ROOT,
    SEED,
    WEIGHT_DECAY,
    BiLSTMClassifier,
    SignDataset,
    plot_confusion,
    plot_curves,
    run_epoch,
)

MIRROR_PROB = 0.3   # chance of flipping a training sign left-right
OWN_WEIGHT = 3      # your takes are shown 3x as often as INCLUDE videos while training


def mirror(x):
    """Mirror a sign left-right so the model works for either hand."""
    t, d = x.shape
    per_hand = d // 2
    blocks = x.reshape(t, 2, per_hand).copy()
    present = np.abs(blocks).sum(axis=-1) > 0                 # (t, 2)
    shape = blocks[..., :63].reshape(t, 2, 21, 3)
    shape[..., 0] *= -1
    blocks[..., :63] = shape.reshape(t, 2, 63)
    if per_hand == 65:     # hands only: absolute wrist position in the frame
        blocks[..., 63] = np.where(present, 1.0 - blocks[..., 63], 0.0)
    else:                  # body features: positions are measured from the body
        blocks[..., 63::2] *= -1
    if present.all(axis=1).mean() > 0.2:                      # two-handed sign: the hands swap sides
        blocks = blocks[:, ::-1]
    return np.ascontiguousarray(blocks).reshape(t, d).astype(np.float32)


class OwnDataset(SignDataset):
    def __getitem__(self, i):
        x, label = super().__getitem__(i)
        if self.augment and self.rng.random() < MIRROR_PROB:
            x = torch.from_numpy(mirror(x.numpy()))
        return x, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=["hands", "body", "face"], default="hands")
    args = parser.parse_args()
    tag = "session_own" if args.features == "hands" else f"session_own_{args.features}"

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    data_dir = ROOT / "data" / ("dataset_own" if args.features == "hands" else f"dataset_own_{args.features}")
    data = np.load(data_dir / "dataset.npz")
    X, y, split, source = data["X"], data["y"], data["split"], data["source"]
    labels = json.loads((data_dir / "labels.json").read_text(encoding="utf-8"))
    n_classes = len(labels)

    tr, va, te = split == 0, split == 1, split == 2
    print(f"Features: {args.features} | train {tr.sum()} (your takes: {(tr & (source == 1)).sum()}) | "
          f"val {va.sum()} | test {te.sum()} (your takes: {(te & (source == 1)).sum()}) | "
          f"{n_classes} signs | input size {X.shape[2]}")

    tr_idx = np.where(tr)[0]
    own_tr = tr_idx[source[tr_idx] == 1]
    train_idx = np.concatenate([tr_idx] + [own_tr] * (OWN_WEIGHT - 1))

    shift = POS_SHIFT.get(args.features, 0.08)
    train_loader = DataLoader(OwnDataset(X[train_idx], y[train_idx], True, shift, SEED),
                              batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(SignDataset(X[va], y[va], False), batch_size=BATCH)
    test_loader = DataLoader(SignDataset(X[te], y[te], False), batch_size=BATCH)

    model = BiLSTMClassifier(X.shape[2], HIDDEN, LAYERS, n_classes, DROPOUT)
    train_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    eval_loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best = {"acc": -1.0, "loss": 1e9, "epoch": 0, "state": None}
    since_best = 0
    start = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        tl, ta, _, _ = run_epoch(model, train_loader, train_loss_fn, optimizer)
        vl, vacc, _, _ = run_epoch(model, val_loader, eval_loss_fn)
        scheduler.step()
        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(vacc)

        if vacc > best["acc"] or (vacc == best["acc"] and vl < best["loss"]):
            best = {"acc": vacc, "loss": vl, "epoch": epoch - 1, "state": copy.deepcopy(model.state_dict())}
            since_best = 0
        else:
            since_best += 1

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | train loss {tl:.3f} acc {ta:.1%} | val loss {vl:.3f} acc {vacc:.1%}")
        if since_best >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (best epoch {best['epoch'] + 1})")
            break

    print(f"Training time: {(time.time() - start) / 60:.1f} min")

    # ---- final evaluation on the untouched test sets
    model.load_state_dict(best["state"])
    _, test_acc, preds, trues = run_epoch(model, test_loader, eval_loss_fn)
    src = source[te]

    def acc(mask):
        return float((preds[mask] == trues[mask]).mean()) if mask.any() else float("nan")

    inc_acc, own_acc = acc(src == 0), acc(src == 1)
    macro_f1 = f1_score(trues, preds, average="macro", labels=np.unique(trues), zero_division=0)

    own_rows = []
    for li, label in enumerate(labels):
        m = (src == 1) & (trues == li)
        if m.any():
            own_rows.append((label, int((preds[m] == li).sum()), int(m.sum())))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    plot_curves(history, best["epoch"], RESULTS_DIR / f"training_curves_{tag}.png",
                f"Training curves (INCLUDE + own takes, {args.features} features)")
    cm_all = confusion_matrix(trues, preds, labels=list(range(n_classes)))
    plot_confusion(cm_all, labels, RESULTS_DIR / f"confusion_matrix_{tag}.png",
                   f"Confusion matrix (INCLUDE session test + own takes, {args.features} features)")
    own_mask = src == 1
    if own_mask.any():
        cm_own = confusion_matrix(trues[own_mask], preds[own_mask], labels=list(range(n_classes)))
        plot_confusion(cm_own, labels, RESULTS_DIR / f"confusion_matrix_own_takes_{tag}.png",
                       f"Confusion matrix (your test takes only, {args.features} features)")

    lines = [f"{label}: {ok}/{total}" for label, ok, total in own_rows]
    (RESULTS_DIR / f"own_takes_report_{tag}.txt").write_text(
        f"Accuracy on your test takes: {own_acc:.1%}\n" + "\n".join(lines), encoding="utf-8")

    metrics = {
        "features": args.features,
        "best_epoch": best["epoch"] + 1,
        "val_accuracy": round(best["acc"], 4),
        "test_accuracy_all": round(test_acc, 4),
        "test_accuracy_include": round(inc_acc, 4),
        "test_accuracy_own_takes": round(own_acc, 4),
        "test_macro_f1": round(float(macro_f1), 4),
    }
    (RESULTS_DIR / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": labels,
            "config": {"input_dim": int(X.shape[2]), "hidden": HIDDEN, "layers": LAYERS,
                       "dropout": DROPOUT, "seq_len": int(X.shape[1]), "features": args.features},
        },
        MODEL_DIR / f"signsetu_bilstm_{tag}.pt",
    )

    print("\n--- Result ---")
    print(f"Features: {args.features}")
    print(f"Best validation accuracy: {best['acc']:.1%} (epoch {best['epoch'] + 1})")
    print(f"Test accuracy, INCLUDE videos from unseen sessions: {inc_acc:.1%}")
    print(f"Test accuracy, YOUR held-out takes:                 {own_acc:.1%}")
    print(f"Test accuracy, all combined: {test_acc:.1%}   macro F1: {macro_f1:.3f}")
    print("Your test takes, correct per sign:")
    for label, ok, total in own_rows:
        print(f"  {label}: {ok}/{total}")
    print(f"Saved model to {MODEL_DIR / ('signsetu_bilstm_' + tag + '.pt')}")


if __name__ == "__main__":
    main()
