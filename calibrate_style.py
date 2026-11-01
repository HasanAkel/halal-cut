"""Calibrate a cheap anime-vs-live-action discriminator:
count unique colors after 4-bit-per-channel quantization on sample frames.
Anime (flat cel shading) should have far fewer unique quantized colors."""
from __future__ import annotations

import sys

import cv2
import numpy as np

from common import WORKSPACE

TESTS = [
    ("HAIKUWI(anime)", WORKSPACE / "HAIKUWI.mp4"),
    ("ToS(live)", WORKSPACE / "sample" / "tos_test120.mov"),
    ("Peach(3D)", WORKSPACE / "sample" / "peach_trailer_480p.mov"),
]


def uniq_colors(frame: np.ndarray, bits: int = 4) -> int:
    q = frame >> bits
    packed = q[:, :, 0].astype(np.uint32) << 8 | q[:, :, 1].astype(np.uint32) << 4 | q[:, :, 2]
    return int(np.unique(packed).size)


def main() -> int:
    cap_qs = (0.15, 0.35, 0.55, 0.75)
    for name, path in TESTS:
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vals = []
        for q in cap_qs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * q))
            ok, frame = cap.read()
            if not ok:
                continue
            small = cv2.resize(frame, (360, 360))
            vals.append(uniq_colors(small))
        cap.release()
        print(f"{name:16s}: unique-quantized-colors per frame = {vals} "
              f"mean={np.mean(vals):.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
