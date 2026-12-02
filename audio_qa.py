"""Before/after audio QA for the VAD-gated karaoke rebuild.

Compares speech-band RMS (300-3800 Hz) of the OLD flat-karaoke output
against the NEW VAD-gated output at the user-reported complaint windows,
at 1 s granularity, plus the VAD speech fraction per window.

Usage:
  python audio_qa.py --old output/Godfather_wedding_fg.halal.h264.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from common import ffmpeg
from speech_vad import band_rms, speech_mask_48k


def decode_mono(path: Path, start: float, dur: float) -> tuple[np.ndarray, int]:
    import soundfile as sf
    tmp = Path("output/work/_qa_slice.wav")
    subprocess.run([
        str(ffmpeg()), "-y", "-v", "error",
        "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
        "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(tmp),
    ], check=True)
    x, sr = sf.read(str(tmp), dtype="float32")
    tmp.unlink(missing_ok=True)
    return x, sr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="output/Godfather_wedding_fg.halal.h264.mp4")
    ap.add_argument("--new", default="output/work/Godfather_wedding180.vad.clean.m4a")
    ap.add_argument("--mix", default="output/work/Godfather_wedding180.mp4")
    ap.add_argument("--windows", default="55,65,75,85,115,125,135,145")
    ap.add_argument("--recompute-mask", action="store_true")
    args = ap.parse_args()

    wins = [float(x) for x in args.windows.split(",")]
    pairs = [(wins[i], wins[i + 1]) for i in range(0, len(wins), 2)]

    mask_path = Path("output/work/speech_mask_48k.npy")
    if mask_path.is_file() and not args.recompute_mask:
        frac = np.load(str(mask_path))
    else:
        frac, _sr = speech_mask_48k(Path("output/work/primary_48k.wav"))
        np.save(str(mask_path), frac)

    report = {}
    for t0, t1 in pairs:
        old_x, sr = decode_mono(Path(args.old), t0, t1 - t0)
        new_x, _ = decode_mono(Path(args.new), t0, t1 - t0)
        mix_x, _ = decode_mono(Path(args.mix), t0, t1 - t0)
        a, b = int(t0 * 48000), min(int(t1 * 48000), len(frac))
        per_sec = []
        for s in range(int(t0), int(t1)):
            i0, i1 = int((s - t0) * sr), int((s + 1 - t0) * sr)
            seg_o = old_x[i0:i1] if i1 <= len(old_x) else old_x[i0:]
            seg_n = new_x[i0:i1] if i1 <= len(new_x) else new_x[i0:]
            m0, m1 = int(s * 48000), int((s + 1) * 48000)   # absolute time
            sf_ = float(np.mean(frac[m0:m1])) if m1 <= len(frac) else 0.0
            per_sec.append({
                "sec": s,
                "old": round(band_rms(seg_o, sr), 4),
                "new": round(band_rms(seg_n, sr), 4),
                "mix": round(band_rms(mix_x[i0:i1], sr), 4),
                "vad": round(sf_, 2),
            })
        key = f"{int(t0)}-{int(t1)}s"
        report[key] = {
            "old_band_rms": round(band_rms(old_x, sr), 4),
            "new_band_rms": round(band_rms(new_x, sr), 4),
            "mix_band_rms": round(band_rms(mix_x, sr), 4),
            "ratio_new_over_old": round(
                band_rms(new_x, sr) / max(band_rms(old_x, sr), 1e-6), 3),
            "per_second": per_sec,
        }
        r = report[key]
        print(f"{key}: mix={r['mix_band_rms']:.4f} "
              f"old={r['old_band_rms']:.4f} new={r['new_band_rms']:.4f} "
              f"(new/old={r['ratio_new_over_old']})")
        for p in per_sec:
            print(f"   {p['sec']:>4}s vad={p['vad']:.2f} "
                  f"mix={p['mix']:.4f} old={p['old']:.4f} new={p['new']:.4f}")

    out = Path("output/work/audio_qa_report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
