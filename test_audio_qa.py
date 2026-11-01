"""Final audio QA: band RMS comparison original vs cleaned on the real
ToS clip audio (primary_48k.wav vs clean_48k.wav)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import welch

from common import OUTPUT_DIR

WORK = OUTPUT_DIR / "work"


def band_rms(x, sr, lo, hi):
    f, p = welch(x, sr, nperseg=8192)
    m = (f >= lo) & (f <= hi)
    return float(np.sqrt(np.trapezoid(p[m], f[m])))


def main() -> int:
    a, sr = sf.read(str(WORK / "primary_48k.wav"), dtype="float32")
    b, _ = sf.read(str(WORK / "clean_48k.wav"), dtype="float32")
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if a.ndim > 1:
        a = a.mean(axis=1)
    if b.ndim > 1:
        b = b.mean(axis=1)
    print(f"samples={n} ({n / sr:.1f}s)")
    for lo, hi, label in [(30, 120, "sub-bass music"), (120, 300, "low music"),
                          (300, 1200, "speech core"), (1200, 4000, "speech highs"),
                          (4000, 12000, "brilliance/cymbals")]:
        ra = band_rms(a, sr, lo, hi)
        rb = band_rms(b, sr, lo, hi)
        db = 20 * np.log10((rb + 1e-12) / (ra + 1e-12))
        print(f"  {label:20s} {lo:5d}-{hi:5d} Hz: {ra:.6f} -> {rb:.6f} ({db:+.1f} dB)")
    # per-10s totals
    print("per-10s wideband RMS reduction:")
    seg = 10 * sr
    for i in range(0, min(n, 120 * sr), seg):
        ra = np.sqrt(np.mean(a[i:i + seg] ** 2))
        rb = np.sqrt(np.mean(b[i:i + seg] ** 2))
        db = 20 * np.log10((rb + 1e-12) / (ra + 1e-12))
        print(f"  {i // sr:3d}-{i // sr + 10:3d}s: {ra:.4f} -> {rb:.4f} ({db:+.1f} dB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
