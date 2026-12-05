"""Loads the trained BiLSTM and predicts a sign from raw landmarks."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .preprocessing import process_sequence

_MODELS = Path(__file__).resolve().parents[1] / "models"
CANDIDATES = [
    "signsetu_bilstm_session_own_face.pt",
    "signsetu_bilstm_session_own_body.pt",
    "signsetu_bilstm_session_own.pt",
    "signsetu_bilstm_session.pt",
]


def _pick_model():
    override = os.environ.get("SIGNSETU_MODEL")
    if override:
        return _MODELS / override
    chosen = _MODELS / "active_model.txt"      # optional: put the model file name you want in this file
    if chosen.exists():
        name = chosen.read_text(encoding="utf-8").strip()
        if name and (_MODELS / name).exists():
            return _MODELS / name
    return next((_MODELS / n for n in CANDIDATES if (_MODELS / n).exists()), _MODELS / CANDIDATES[-1])


MODEL_PATH = _pick_model()


class BiLSTMClassifier(nn.Module):
    """Same architecture as in scripts/train_model.py (keep them identical)."""

    def __init__(self, input_dim, hidden, layers, num_classes, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2 * 2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        feat = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        return self.fc(self.drop(feat))


class SignPredictor:
    def __init__(self, path=MODEL_PATH):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        self.name = Path(path).name
        self.features = cfg.get("features", "hands")
        self.labels = ckpt["labels"]
        self.model = BiLSTMClassifier(
            cfg["input_dim"], cfg["hidden"], cfg["layers"], len(self.labels), cfg["dropout"]
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        print(f"Loaded model file: {self.name} ({self.features} features)")

    def predict(self, frames, pose=None):
        """frames: (n, 2 hands, 21 points, 3). pose: (n, 3, 2) nose and shoulders (body models only)."""
        raw = np.asarray(frames, dtype=np.float32)
        if raw.ndim != 4 or raw.shape[1:] != (2, 21, 3):
            raise ValueError("frames must have shape (n, 2, 21, 3)")

        if self.features in ("body", "face"):
            if pose is None:
                raise ValueError("This model needs pose data (nose and shoulders).")
            p = np.asarray(pose, dtype=np.float32)
            if p.ndim != 3 or p.shape[1:] != (3, 2) or len(p) != len(raw):
                raise ValueError("pose must have shape (n, 3, 2) and match frames")
            feats = process_sequence(raw, p, mode=self.features)
        else:
            feats = process_sequence(raw)

        if feats is None:
            return None
        with torch.no_grad():
            logits = self.model(torch.from_numpy(feats).unsqueeze(0))
            probs = torch.softmax(logits, dim=1)[0].numpy()
        top = np.argsort(probs)[::-1][:3]
        return {
            "label": self.labels[int(top[0])],
            "confidence": float(probs[top[0]]),
            "top3": [{"label": self.labels[int(i)], "confidence": float(probs[i])} for i in top],
        }
