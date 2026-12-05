"""
Check the quality of the takes you recorded in the Collect data tab (data/collected).

Usage (project root, venv active):
  python backend\\scripts\\check_takes.py

For every sign it shows how many takes you have and whether the hands and the body
(nose and shoulders) were tracked well, and warns about takes that will not help training.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.preprocessing import process_sequence  # noqa: E402

BASE = ROOT / "data" / "collected"
MIN_TAKES = 12


def analyse(take_file):
    raw = np.load(take_file)
    pose_file = take_file.with_name("pose_" + take_file.stem[len("take_"):] + ".npy")
    pose = np.load(pose_file) if pose_file.exists() else None

    hands = float(np.mean(np.abs(raw).sum(axis=(1, 2, 3)) > 0))
    body, inframe = None, None
    if pose is not None and len(pose) == len(raw):
        body = float(np.mean(np.abs(pose).sum(axis=(1, 2)) > 0))
        nose, shoulders = pose[:, 0], pose[:, 1:3]
        ok = (nose[:, 1] > 0.02) & (shoulders[:, :, 1] < 0.98).all(axis=1) & \
             (shoulders[:, :, 0] > 0.02).all(axis=1) & (shoulders[:, :, 0] < 0.98).all(axis=1)
        inframe = float(np.mean(ok))
    usable = process_sequence(raw, pose if body is not None else None) is not None
    return {"frames": len(raw), "hands": hands, "body": body, "inframe": inframe,
            "usable": usable, "has_pose": pose is not None}


def pct(v):
    return "  -" if v is None else f"{v:4.0%}"


def main():
    if not BASE.exists():
        sys.exit("data/collected not found. Record some takes in the Collect data tab first.")

    print(f"{'sign':<16}{'takes':>6}{'body':>6}{'usable':>7}{'frames':>8}{'hands':>7}{'body%':>7}{'in-frame':>10}")
    problems = []
    total = 0
    for folder in sorted(p for p in BASE.iterdir() if p.is_dir()):
        files = sorted(folder.glob("take_*.npy"))
        if not files:
            continue
        rows = [analyse(f) for f in files]
        total += len(rows)
        n_pose = sum(r["has_pose"] for r in rows)
        n_use = sum(r["usable"] for r in rows)
        med = lambda key: np.median([r[key] for r in rows if r[key] is not None]) if any(r[key] is not None for r in rows) else None  # noqa: E731
        print(f"{folder.name:<16}{len(rows):>6}{n_pose:>6}{n_use:>7}{med('frames'):>8.0f}"
              f"{pct(med('hands')):>7}{pct(med('body')):>7}{pct(med('inframe')):>10}")

        if n_pose < len(rows):
            problems.append(f"{folder.name}: {len(rows) - n_pose} take(s) have no body data (recorded before the update)")
        if n_use < len(rows):
            problems.append(f"{folder.name}: {len(rows) - n_use} take(s) are unusable (too few hand frames)")
        if med("hands") is not None and med("hands") < 0.25:
            problems.append(f"{folder.name}: hands were tracked in only {med('hands'):.0%} of frames, keep your hand in view while signing")
        if med("inframe") is not None and med("inframe") < 0.8:
            problems.append(f"{folder.name}: your nose or shoulders were out of the frame in many frames, sit back a little")
        if len(rows) < MIN_TAKES:
            problems.append(f"{folder.name}: {len(rows)} of {MIN_TAKES} takes so far")

    print(f"\nTotal takes: {total}")
    if problems:
        print("Things to look at:")
        for p in problems:
            print("  - " + p)
    else:
        print("All signs look good.")


if __name__ == "__main__":
    main()
