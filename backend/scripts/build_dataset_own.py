"""
Add your own recorded takes (data/collected) to the INCLUDE dataset.

Usage (project root, venv active):
  python backend\\scripts\\build_dataset_own.py --features hands
  python backend\\scripts\\build_dataset_own.py --features body
  python backend\\scripts\\build_dataset_own.py --features face

hands : uses data/dataset       (build it with build_dataset.py --features hands)
body  : uses data/dataset_body  (build it with build_dataset.py --features body)
face  : uses data/dataset_face  (build it with build_dataset.py --features face)
        body and face only use takes that were recorded with body data (pose_*.npy files)

Writes data/dataset_own, data/dataset_own_body or data/dataset_own_face:
  dataset.npz   X, y, split (0 train, 1 val, 2 test), source (0 = INCLUDE, 1 = your takes), videos
  labels.json
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.preprocessing import FEATURE_DIM_BODY, FEATURE_DIM_FACE, FEATURE_DIM_HANDS, process_sequence  # noqa: E402

DIMS = {"hands": FEATURE_DIM_HANDS, "body": FEATURE_DIM_BODY, "face": FEATURE_DIM_FACE}
BASE_DIRS = {"hands": "dataset", "body": "dataset_body", "face": "dataset_face"}
OWN_DIRS = {"hands": "dataset_own", "body": "dataset_own_body", "face": "dataset_own_face"}

COLLECTED = ROOT / "data" / "collected"


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def own_split(n):
    """Takes are in recording order: first ones train, then one validation, the last ones test."""
    split = np.zeros(n, dtype=np.int8)
    if n >= 8:
        n_test, n_val = max(2, round(0.3 * n)), 1
    elif n >= 5:
        n_test, n_val = 2, 1
    elif n >= 3:
        n_test, n_val = 1, 0
    else:
        n_test, n_val = 0, 0
    if n_test:
        split[n - n_test:] = 2
    if n_val:
        split[n - n_test - n_val:n - n_test] = 1
    return split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=["hands", "body", "face"], default="hands")
    args = parser.parse_args()
    use_body = args.features in ("body", "face")

    base_dir = ROOT / "data" / BASE_DIRS[args.features]
    out_dir = ROOT / "data" / OWN_DIRS[args.features]
    expected_dim = DIMS[args.features]

    base_file = base_dir / "dataset.npz"
    if not base_file.exists():
        sys.exit(f"{base_file} not found. Run: python backend\\scripts\\build_dataset.py --features {args.features}")
    base = np.load(base_file)
    X, y, split = base["X"], base["y"], base["split_session"]
    if X.shape[2] != expected_dim:
        sys.exit(f"The base dataset has {X.shape[2]} features, expected {expected_dim}. "
                 f"Rebuild it: python backend\\scripts\\build_dataset.py --features {args.features}")
    labels = json.loads((base_dir / "labels.json").read_text(encoding="utf-8"))

    new_X, new_y, new_split, new_names = [], [], [], []
    summary = []
    no_pose = 0
    for li, label in enumerate(labels):
        folder = COLLECTED / slugify(label)
        files = sorted(folder.glob("take_*.npy")) if folder.exists() else []
        feats, names = [], []
        for f in files:
            pose = None
            if use_body:
                pf = f.with_name("pose_" + f.stem[len("take_"):] + ".npy")
                if not pf.exists():
                    no_pose += 1
                    continue
                pose = np.load(pf)
            feat = process_sequence(np.load(f), pose, mode=args.features)
            if feat is None:
                continue
            feats.append(feat)
            names.append(f"{folder.name}/{f.stem}")
        if not feats:
            continue
        sp = own_split(len(feats))
        new_X.extend(feats)
        new_y.extend([li] * len(feats))
        new_split.extend(sp.tolist())
        new_names.extend(names)
        summary.append((label, len(files), len(feats), int((sp == 0).sum()), int((sp == 1).sum()), int((sp == 2).sum())))

    if not new_X:
        sys.exit("No usable takes found in data/collected. Record some in the Collect data tab first.")

    X_all = np.concatenate([X, np.stack(new_X).astype(np.float32)])
    y_all = np.concatenate([y, np.array(new_y, dtype=np.int64)])
    split_all = np.concatenate([split, np.array(new_split, dtype=np.int8)])
    source = np.concatenate([np.zeros(len(X), dtype=np.int8), np.ones(len(new_X), dtype=np.int8)])
    videos = np.concatenate([base["videos"], np.array(new_names)])

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "dataset.npz", X=X_all, y=y_all, split=split_all, source=source, videos=videos)
    shutil.copy(base_dir / "labels.json", out_dir / "labels.json")

    print(f"--- Your takes ({args.features} features) ---")
    print(f"{'sign':<16}{'recorded':>9}{'usable':>8}{'train':>7}{'val':>5}{'test':>6}")
    for label, rec, use, a, b, c in summary:
        print(f"{label:<16}{rec:>9}{use:>8}{a:>7}{b:>5}{c:>6}")
    if use_body and no_pose:
        print(f"Skipped {no_pose} older takes that have no body data (record them again to use them).")
    print(f"\nINCLUDE videos: {len(X)}   your takes: {len(new_X)}   combined: {X_all.shape}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
