"""Extract orig-vs-blurred frame pairs for visual verification.

Usage:
  python verify_frames.py --blur <blurred.mp4> --orig <orig.mp4> --out <dir> --times 170,171.5,85,100,120
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def grab(cap, t: float):
    cap.set(cv2.CAP_PROP_POS_MSEC, int(t * 1000))
    ok, frame = cap.read()
    return frame if ok else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blur", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--times", required=True, help="comma-separated seconds")
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cb = cv2.VideoCapture(args.blur)
    co = cv2.VideoCapture(args.orig)
    tiles = []
    for ts in (float(x) for x in args.times.split(",")):
        fb = grab(cb, ts)
        fo = grab(co, ts)
        if fb is None or fo is None:
            print(f"skip {ts}: read failed")
            continue
        h = args.width * fb.shape[0] // fb.shape[1]
        fb = cv2.resize(fb, (args.width, h))
        fo = cv2.resize(fo, (args.width, h))
        pair = np.vstack([fo, fb])
        cv2.putText(pair, f"t={ts:.1f}s  orig(top) / blurred(bottom)",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2, cv2.LINE_AA)
        name = f"{out.name}_t{int(ts * 10):05d}.jpg"
        cv2.imwrite(str(out / f"t{int(ts*10):05d}.jpg"), pair)
        tiles.append(pair)
        print(f"saved t={ts}")
    cb.release()
    co.release()
    if tiles:
        w = min(t.shape[1] for t in tiles)
        tiles = [cv2.resize(t, (w, t.shape[0] * w // t.shape[1])) for t in tiles]
        grid = np.vstack(tiles)
        cv2.imwrite(str(out / "grid.jpg"), grid)
        print(f"grid: {out / 'grid.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
