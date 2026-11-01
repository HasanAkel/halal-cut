"""Sanity test: does the deepfilter-stream (DeepFilterNet3 ONNX) denoiser
suppress music-like content? Generates test audio with ffmpeg, enhances,
reports band RMS before/after."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from common import OUTPUT_DIR, ffmpeg

WORK = OUTPUT_DIR / "work"


def make_test_wav(path: Path, seconds: float = 12.0) -> None:
    """Speech-like = amplitude-modulated noise bursts in voice band;
    music-like = chord of sine tones + slow sweep, continuous."""
    # "speech": band-limited noise, gated 0.4s on / 0.35s off (speech rhythm)
    # "music": 3 sustained sine tones (A3, C#4, E4 = A major) + vibrato sweep
    d = seconds
    speech = (
        f"anoisesrc=color=pink:duration={d}:amplitude=0.5,"
        f"highpass=f=200,lowpass=f=3400,volume='if(lt(mod(t,0.75),0.4),1,0)':eval=frame[sp]"
    )
    music = (
        f"sine=frequency=220:duration={d}[a];"
        f"sine=frequency=277:duration={d}[b];"
        f"sine=frequency=330:duration={d}[c];"
        f"[a][b][c]amix=inputs=3:normalize=0,volume=0.25[mu]"
    )
    cmd = [
        str(ffmpeg()), "-y", "-v", "error",
        "-filter_complex", f"{music};{speech};[mu][sp]amix=inputs=2:normalize=0,aresample=48000",
        "-ac", "1", "-ar", "48000", "-t", str(d),
        "-c:a", "pcm_s16le", str(path),
    ]
    subprocess.run(cmd, check=True)


def band_rms(x: np.ndarray, sr: int, lo: int, hi: int) -> float:
    from scipy.signal import welch
    f, p = welch(x.mean(axis=1) if x.ndim > 1 else x, sr, nperseg=4096)
    m = (f >= lo) & (f <= hi)
    return float(np.sqrt(np.trapezoid(p[m], f[m])))


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    test_wav = WORK / "df_test_in.wav"
    out_wav = WORK / "df_test_out.wav"
    if not test_wav.is_file():
        print("generating test audio (music + speech-like bursts)...")
        make_test_wav(test_wav)

    x, sr = sf.read(str(test_wav), dtype="float32")
    print(f"in : sr={sr} samples={x.shape} rms={np.sqrt(np.mean(x ** 2)):.4f}")

    from deepfilter_stream import Denoiser
    den = Denoiser()
    # process in 10 s chunks (streaming API accepts any length)
    y = den.process(x.reshape(-1).astype(np.float32), sr=sr)
    tail = den.flush()
    if tail is not None and len(tail):
        y = np.concatenate([y, tail])
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    sf.write(str(out_wav), y, sr, subtype="PCM_16")
    print(f"out: samples={y.shape} rms={np.sqrt(np.mean(y ** 2)):.4f}")

    for lo, hi, label in [(80, 200, "low music band"), (200, 3400, "voice band"),
                          (3400, 8000, "high band")]:
        r_in = band_rms(x, sr, lo, hi)
        r_out = band_rms(y, sr, lo, hi)
        db = 20 * np.log10((r_out + 1e-12) / (r_in + 1e-12))
        print(f"  {label:16s} {lo:5d}-{hi:5d} Hz : {r_in:.5f} -> {r_out:.5f}  ({db:+.1f} dB)")
    print("OK: music bands should drop strongly, voice band less so.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
