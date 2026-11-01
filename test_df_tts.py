"""Proper DF3 validation: real TTS speech (Windows SAPI) + music mix ->
enhance -> confirm speech survives, music is suppressed."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from common import OUTPUT_DIR, ffmpeg
from test_df import band_rms

WORK = OUTPUT_DIR / "work"


def make_tts(path: Path) -> None:
    ps = r'''
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SetOutputToWaveFile("PLACEHOLDER", [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(48000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono))
$s.Rate = 0
$s.Volume = 100
$s.Speak("Hello, this is a test of dialogue preservation. The weather today is sunny with a chance of rain in the afternoon. Please remember to buy milk and bread on your way home.")
$s.Dispose()
'''
    ps = ps.replace("PLACEHOLDER", str(path))
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    tts = WORK / "tts.wav"
    mix = WORK / "tts_music_mix.wav"
    out = WORK / "tts_music_clean.wav"
    if not tts.is_file():
        print("generating Windows TTS speech...")
        make_tts(tts)

    d = 20.0
    subprocess.run([
        str(ffmpeg()), "-y", "-v", "error",
        "-i", str(tts),
        "-filter_complex",
        f"sine=frequency=220:duration={d}[a];"
        f"sine=frequency=277:duration={d}[b];"
        f"sine=frequency=440:duration={d}[c];"
        f"[a][b][c]amix=inputs=3:normalize=0,volume=0.3[mu];"
        f"[0:a]aformat=sample_rates=48000:channel_layouts=mono,volume=1.2,"
        f"adelay=1000,apad=whole_dur={d}[sp];"
        f"[mu][sp]amix=inputs=2:normalize=0",
        "-ac", "1", "-ar", "48000", "-t", str(d), "-c:a", "pcm_s16le", str(mix),
    ], check=True)

    x, sr = sf.read(str(mix), dtype="float32")
    from deepfilter_stream import Denoiser
    den = Denoiser()
    y = np.asarray(den.process(x.astype(np.float32).reshape(-1), sr=sr), dtype=np.float32)
    tail = den.flush()
    if tail is not None and len(tail):
        y = np.concatenate([y, np.asarray(tail, dtype=np.float32)])
    y1 = y.reshape(-1, 1)
    sf.write(str(out), y1, sr, subtype="PCM_16")

    print(f"in rms={np.sqrt(np.mean(x**2)):.4f}  out rms={np.sqrt(np.mean(y**2)):.4f}")
    for lo, hi, label in [(80, 200, "music low band"), (200, 3400, "voice band"),
                          (3400, 8000, "high band")]:
        r_in = band_rms(x, sr, lo, hi)
        r_out = band_rms(y, sr, lo, hi)
        db = 20 * np.log10((r_out + 1e-12) / (r_in + 1e-12))
        print(f"  {label:16s}: {r_in:.5f} -> {r_out:.5f}  ({db:+.1f} dB)")
    print("Expected: music bands strongly negative, voice band mildly reduced.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
