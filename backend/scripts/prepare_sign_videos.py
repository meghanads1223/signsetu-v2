"""
Prepare one clean reference video per sign for the Speech to sign page.

For every sign it picks the INCLUDE clip where the hands were tracked best, cuts away the idle time
before and after the sign, and converts it to a small web-friendly MP4 (no sound).

Output: frontend/public/signs/<sign>.mp4

Usage (project root, venv active):
  pip install imageio-ffmpeg
  python backend\\scripts\\prepare_sign_videos.py            # all signs
  python backend\\scripts\\prepare_sign_videos.py --limit 2  # quick test
  python backend\\scripts\\prepare_sign_videos.py --force    # redo existing videos
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import imageio_ffmpeg
except ImportError:
    sys.exit("Please run: pip install imageio-ffmpeg")

ROOT = Path(__file__).resolve().parents[2]
LANDMARKS = ROOT / "data" / "landmarks"
OUT_DIR = ROOT / "frontend" / "public" / "signs"
KEPT = ("saved", "cached", "low_hands")
PAD_FRAMES = 6          # keep a little time around the sign
MAX_CANDIDATES = 3      # clips to try per sign if one fails to convert


def candidates(rows):
    """Best clips first: hands tracked in most frames, and not too long or too short."""
    def score(r):
        frames = int(r["frames"])
        length_ok = 1 if 40 <= frames <= 150 else 0
        return (length_ok, float(r["hand_ratio"]))
    return sorted(rows, key=score, reverse=True)[:MAX_CANDIDATES]


def convert(ffmpeg, row, out_file):
    src = ROOT / row["source"]
    stem = src.stem
    hand_file = LANDMARKS / row["slug"] / f"{stem}.npy"
    start, duration = 0.0, None
    if hand_file.exists():
        arr = np.load(hand_file)
        idx = np.where(np.abs(arr).sum(axis=(1, 2, 3)) > 0)[0]
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        if len(idx):
            first = max(int(idx[0]) - PAD_FRAMES, 0)
            last = min(int(idx[-1]) + PAD_FRAMES, len(arr) - 1)
            start = first / fps
            duration = (last - first + 1) / fps

    cmd = [ffmpeg, "-y", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-an", "-vf", "scale=-2:480", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_file)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    ok = result.returncode == 0 and out_file.exists() and out_file.stat().st_size > 1000
    return ok, result.stderr.strip()[-200:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = LANDMARKS / "manifest.csv"
    if not manifest.exists():
        sys.exit("data/landmarks/manifest.csv not found. Run extract_landmarks.py first.")
    with open(manifest, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] in KEPT]

    by_sign = {}
    for r in rows:
        by_sign.setdefault(r["slug"], []).append(r)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slugs = sorted(by_sign)
    if args.limit:
        slugs = slugs[: args.limit]

    done, failed = 0, []
    for i, slug in enumerate(slugs, 1):
        label = by_sign[slug][0]["label"]
        out_file = OUT_DIR / f"{slug}.mp4"
        if out_file.exists() and not args.force:
            print(f"[{i}/{len(slugs)}] {label}: already done")
            done += 1
            continue
        ok, err = False, ""
        for row in candidates(by_sign[slug]):
            ok, err = convert(ffmpeg, row, out_file)
            if ok:
                size = out_file.stat().st_size / 1024
                print(f"[{i}/{len(slugs)}] {label}: {Path(row['source']).name} -> {out_file.name} ({size:.0f} KB)")
                break
        if ok:
            done += 1
        else:
            failed.append(label)
            print(f"[{i}/{len(slugs)}] {label}: FAILED {err}")

    print(f"\nDone: {done} / {len(slugs)}   Failed: {len(failed)} {failed if failed else ''}")
    print(f"Videos are in {OUT_DIR}")


if __name__ == "__main__":
    main()
