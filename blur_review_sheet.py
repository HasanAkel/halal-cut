"""Men-safety review sheet: one tile per blurred region, from the ORIGINAL.

Reads `blur_segments` (written by video_blur.py into the audit JSON) and,
for every final blur segment, crops the blurred box from the original video
at the segment's start, middle and end frames. Each tile is labelled with
its source (detect / recall/salvage / focus), uid and time, so a human can
scan hundreds of blur decisions in a minute and spot any man.

    C:\\pm\\vc\\Scripts\\python blur_review_sheet.py --input clip.mp4 \\
        --audit out.audit.json --out review.jpg [--max 300]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import iter_frames  # noqa: E402

TILE_W, TILE_H = 120, 160
COLORS = {"detect": (0, 200, 0), "recall/salvage": (0, 200, 255),
          "focus": (0, 0, 255)}


def _box_at(seg: dict, f: int) -> tuple:
    a, b = seg["frames"]
    t = 0.0 if b <= a else min(1.0, max(0.0, (f - a) / (b - a)))
    return tuple(seg["box0"][i] + t * (seg["box1"][i] - seg["box0"][i])
                 for i in range(4))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=400,
                    help="max segments (longest first)")
    args = ap.parse_args()

    doc = json.loads(Path(args.audit).read_text(encoding="utf-8"))
    segs = doc.get("blur_segments") or []
    if not segs:
        print("audit has no blur_segments (run video_blur.py first)")
        return 1
    segs = sorted(segs, key=lambda s: -(s["frames"][1] - s["frames"][0]))
    segs = sorted(segs[:args.max], key=lambda s: s["frames"][0])
    want: dict[int, list[tuple[int, int]]] = {}
    for i, s in enumerate(segs):
        a, b = s["frames"]
        for k, f in enumerate(sorted({a, (a + b) // 2, b})):
            want.setdefault(f, []).append((i, k))
    tiles: dict[tuple[int, int], np.ndarray] = {}
    for f, frame in iter_frames(args.input, want.keys()):
        H, W = frame.shape[:2]
        for i, k in want[f]:
            x, y, w, h = _box_at(segs[i], f)
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(W, int(x + w)), min(H, int(y + h))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            tiles[(i, k)] = cv2.resize(frame[y0:y1, x0:x1], (TILE_W, TILE_H))
    rows = []
    for i, s in enumerate(segs):
        row = [tiles.get((i, k), np.zeros((TILE_H, TILE_W, 3), np.uint8))
               for k in range(3)]
        strip = np.hstack(row)
        cap = np.zeros((18, strip.shape[1], 3), np.uint8)
        col = COLORS.get(s.get("source"), (255, 255, 255))
        cv2.putText(cap, f"{s.get('source')} uid {s['uid']} "
                    f"{s['sec'][0]:.1f}-{s['sec'][1]:.1f}s", (3, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
        rows.append(np.vstack([cap, strip]))
    cols = 5
    blank = np.zeros_like(rows[0])
    while len(rows) % cols:
        rows.append(blank)
    grid = np.vstack([np.hstack(rows[r:r + cols])
                      for r in range(0, len(rows), cols)])
    cv2.imwrite(args.out, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    by_src: dict[str, int] = {}
    for s in segs:
        by_src[s.get("source", "?")] = by_src.get(s.get("source", "?"), 0) + 1
    print(f"{len(segs)} blur segments -> {args.out} {by_src}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
