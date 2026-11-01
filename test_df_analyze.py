"""Per-second RMS analysis of the TTS+music test: is speech kept while
music-only sections (first 1 s, and gaps between TTS sentences) are removed?"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from common import OUTPUT_DIR

WORK = OUTPUT_DIR / "work"


def per_sec_rms(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = len(x) // sr
    return np.array([np.sqrt(np.mean(x[i * sr:(i + 1) * sr] ** 2)) for i in range(n)])


def main() -> int:
    mix = WORK / "tts_music_mix.wav"
    out = WORK / "tts_music_clean.wav"
    a = per_sec_rms(mix)
    b = per_sec_rms(out)
    print("sec  in_rms  out_rms  delta_db")
    for i in range(min(len(a), len(b))):
        db = 20 * np.log10((b[i] + 1e-10) / (a[i] + 1e-10))
        print(f"{i:3d}  {a[i]:.4f}  {b[i]:.4f}  {db:+6.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
