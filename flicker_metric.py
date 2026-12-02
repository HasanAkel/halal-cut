"""Blur coverage timeline: quantify flicker (pops) and coverage continuity.

coverage(t) = fraction of frame pixels where |blurred - orig| > 25.
A healthy (ramped/held) run has few 0<->nonzero transitions and short
zero-gaps between covered stretches; hard on/off shows many.

Usage:
  python flicker_metric.py --blur out.mp4 --orig src.mp4 --start 85 --end 115
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blur", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--step", type=float, default=1 / 6, help="sample step (s)")
    args = ap.parse_args()

    cb = cv2.VideoCapture(args.blur)
    co = cv2.VideoCapture(args.orig)
    fps = cb.get(cv2.CAP_PROP_FPS) or 24.0
    rows = []
    t = args.start
    while t <= args.end:
        cb.set(cv2.CAP_PROP_POS_MSEC, int(t * 1000))
        co.set(cv2.CAP_PROP_POS_MSEC, int(t * 1000))
        okb, fb = cb.read()
        oko, fo = co.read()
        if not okb or not oko:
            t += args.step
            continue
        small_b = cv2.resize(fb, (320, 180))
        small_o = cv2.resize(fo, (320, 180))
        diff = cv2.absdiff(small_b, small_o).max(axis=2)
        rows.append((t, float((diff > 25).mean())))
        t += args.step
    cb.release()
    co.release()

    if not rows:
        print("no frames read")
        return 1
    cov = np.array([r for _, r in rows])
    on = cov > 0.005
    pops = int(np.sum(on[1:] != on[:-1]))
    # longest run of consecutive uncovered samples between covered ones
    longest_gap, cur = 0, 0
    seen_any = False
    for v in on:
        if v:
            seen_any = True
            longest_gap = max(longest_gap, cur)
            cur = 0
        elif seen_any:
            cur += 1
    longest_gap = max(longest_gap, cur)
    print(f"window {args.start:g}-{args.end:g}s  samples={len(rows)}  "
          f"coverage mean={cov.mean():.3f}  covered={on.mean():.0%}  "
          f"on/off pops={pops}  longest_uncovered={longest_gap} samples "
          f"({longest_gap * args.step:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
