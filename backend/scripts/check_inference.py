"""Sanity check: run the live inference code on saved landmark files."""
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference import SignPredictor  # noqa: E402


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def main():
    predictor = SignPredictor()
    files = sorted((ROOT / "data" / "landmarks").glob("*/*.npy"))
    random.seed(1)
    sample = random.sample(files, 60)

    correct = 0
    for f in sample:
        result = predictor.predict(np.load(f))
        if result and slug(result["label"]) == f.parent.name:
            correct += 1
    print(f"Correct: {correct} / {len(sample)}  ({correct / len(sample):.0%})")


if __name__ == "__main__":
    main()