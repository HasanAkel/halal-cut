"""Verify DeepFilterNet3 audio enhancement with the fast_ort patch.

Extracts a short audio slice, runs the DF3 enhancement, reports timing and
RMS reduction (music/sfx should drop, speech should stay).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> int:
    import subprocess

    from common import OUTPUT_DIR, ffmpeg, run
    import audio_clean

    work = OUTPUT_DIR / "bench_df3_test"
    work.mkdir(parents=True, exist_ok=True)
    wav = work / "slice48k.wav"
    if not wav.is_file():
        print("Extracting 15s audio slice...", flush=True)
        run([str(ffmpeg()), "-y", "-v", "error", "-ss", "60", "-t", "15",
             "-i", "HAIKUWI.mp4", "-map", "0:a:0", "-vn", "-sn",
             "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(wav)])
    out = work / "slice_clean.wav"

    t0 = time.perf_counter()
    audio_clean.enhance_deepfilter(wav, out)
    dt = time.perf_counter() - t0
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    y, _ = sf.read(str(out), dtype="float32", always_2d=True)
    n = min(len(x), len(y))
    rx = float(np.sqrt(np.mean(x[:n] ** 2)))
    ry = float(np.sqrt(np.mean(y[:n] ** 2)))
    print(f"\nenhance time: {dt:.1f}s for 15s audio "
          f"({15.0 / dt:.1f}x realtime)", flush=True)
    print(f"widedband RMS: {rx:.4f} -> {ry:.4f} "
          f"({20 * np.log10((ry + 1e-12) / (rx + 1e-12)):+.1f} dB)", flush=True)
    print("DF3_OK" if dt < 120 else "DF3_STILL_SLOW", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
