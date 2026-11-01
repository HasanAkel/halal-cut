"""Audio stage: extract -> speech enhancement (DeepFilterNet) -> encode.

DeepFilterNet3 is a *speech enhancement* model: it reconstructs clean speech
and suppresses everything else (music, ambience, noise). That is exactly what
we want for "Halal Cut": keep the dialogue, remove the music.

Strategy per run:
  1. Probe the input with ffprobe, pick the primary dialogue track
     (explicit --audio-index, else stream flagged default, else most channels).
  2. Decode just that stream to a 48 kHz stereo WAV (DeepFilterNet's rate).
  3. Enhance with DeepFilterNet in overlapping chunks (DF operates on a
     48 kHz stream; chunks are long so boundary artifacts stay negligible).
  4. Peak-normalize the result (enhancement can lower overall level), encode
     to AAC 192k.

Fallback (documented limitation): if deepfilternet is not installed/importable
we use demucs `htdemucs` and take the `vocals` stem as the dialogue-ish track.
Note: demucs *keeps singing* (a sung voice is "vocals"), so background songs
would survive as acapella - a known, much weaker result. DeepFilterNet is the
primary and strongly preferred path.

The `--keep-ambience` idea (mix a small amount of the original back in for
naturalness) is exposed as environment variable HALAL_KEEP_AMBIENCE=0..1
(default 0 = dialogue only). It blends the original mix under the enhanced
speech: HALAL_KEEP_AMBIENCE=0.15 keeps 15% of music/room tone.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import OUTPUT_DIR, WORKSPACE, audio_streams, duration_of, ffmpeg, pick_primary_audio, probe, run


def extract_wav(src: Path, wav48: Path, aidx: int, duration: float, start: float = 0.0) -> None:
    """Decode primary audio stream to 48kHz stereo s16 wav."""
    cmd = [
        str(ffmpeg()), "-y", "-v", "error",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        "-i", str(src),
        "-map", f"0:a:{aidx}",
        "-vn", "-sn", "-dn",
        "-ac", "2", "-ar", "48000",
        "-c:a", "pcm_s16le",
        str(wav48),
    ]
    run(cmd)


def enhance_deepfilter(wav_in: Path, wav_out: Path) -> None:
    """DeepFilterNet3 speech enhancement via ONNX Runtime (deepfilter-stream).

    Primary engine: pure pip install (onnxruntime), no Rust toolchain and no
    torch needed. Streaming inference with per-channel state, processed in
    blocks so even multi-hour movies stay memory-friendly. The ~13 MB ONNX
    model downloads once and is cached by the package.
    """
    import soundfile as sf
    from deepfilter_stream import DeepFilterModel

    x, sr = sf.read(str(wav_in), dtype="float32", always_2d=True)  # (n, ch)
    if sr != 48000:
        raise RuntimeError(f"expected 48 kHz input, got {sr}")
    n, nch = x.shape
    model = DeepFilterModel()
    streams = [model.new_stream() for _ in range(nch)]
    block = 60 * sr  # 60 s blocks
    print(f"  DeepFilterNet3 (ONNX): {n / sr:.0f}s, {nch}ch, block={block // sr}s")
    done = 0
    with sf.SoundFile(str(wav_out), "w", samplerate=sr, channels=nch,
                      subtype="PCM_16") as f:
        for start in range(0, n, block):
            seg = x[start:start + block]
            outs = []
            for ch in range(nch):
                y = streams[ch].process(np.ascontiguousarray(seg[:, ch]), sr)
                outs.append(y)
            m = min(len(o) for o in outs)
            f.write(np.stack([o[:m] for o in outs], axis=1))
            done += len(seg)
            print(f"  enhanced {min(done, n) / sr:6.0f}s / {n / sr:.0f}s")
        # drain stream tails
        tails = []
        for s in streams:
            t = s.flush()
            tails.append(np.asarray(t, dtype=np.float32).reshape(-1)
                         if t is not None else np.zeros(0, dtype=np.float32))
        m = min(len(t) for t in tails)
        if m:
            f.write(np.stack([t[:m] for t in tails], axis=1))
    print("  DeepFilterNet3 enhancement done")


def enhance_demucs(wav_in: Path, workdir: Path) -> Path:
    """Fallback: demucs htdemucs, take vocals stem. SEE WARNING in module docstring."""
    print("  WARNING: falling back to demucs - vocals stem KEEPS SINGING (weak music removal)")
    out_dir = workdir / "demucs_out"
    cmd = [
        sys.executable, "-m", "demucs.separate",
        "-n", "htdemucs",
        "--two-stems", "vocals",
        "-o", str(out_dir),
        str(wav_in),
    ]
    run(cmd)
    stems = sorted((out_dir / "htdemucs" / wav_in.stem).glob("vocals.wav"))
    if not stems:
        raise RuntimeError("demucs did not produce vocals.wav")
    return stems[0]


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def encode_aac(wav_clean: Path, out_audio: Path, wav_orig: Path | None = None,
               bitrate: str = "192k") -> None:
    """Encode cleaned wav to AAC (default 192k; --quality max uses 256k)."""
    keep = float(os.environ.get("HALAL_KEEP_AMBIENCE", "0"))
    src = wav_clean
    tmp = None
    if 0.0 < keep <= 1.0 and wav_orig is not None and wav_orig.is_file():
        import soundfile as sf

        clean, sr1 = sf.read(str(wav_clean), dtype="float32", always_2d=True)
        orig, sr2 = sf.read(str(wav_orig), dtype="float32", always_2d=True)
        if sr1 != sr2:
            raise RuntimeError("sample rate mismatch during ambience blend")
        n = min(len(clean), len(orig))
        mix = clean[:n] * (1.0 - keep) + orig[:n] * keep
        peak = float(np.max(np.abs(mix)) or 1.0)
        if peak > 0.999:
            mix *= 0.999 / peak
        tmp = wav_clean.with_suffix(".blend.wav")
        sf.write(str(tmp), mix, sr1, subtype="PCM_16")
        src = tmp
        print(f"  Blending {keep:.0%} original ambience back in")
    try:
        run([
            str(ffmpeg()), "-y", "-v", "error",
            "-i", str(src),
            "-c:a", "aac", "-b:a", bitrate,
            str(out_audio),
        ])
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def clean_audio_karaoke(
    src: Path,
    out_audio: Path,
    audio_index: int | None = None,
    start: float = 0.0,
    duration: float | None = None,
    workdir: Path | None = None,
    bitrate: str = "192k",
    full_wav: Path | None = None,
    stems_dir: Path | None = None,
) -> dict:
    """Karaoke-style music removal (voices left LITERALLY unprocessed).

    demucs htdemucs separates the mix into `vocals` and `no_voices`
    (instrumental). The output track is rebuilt as
        original_mix - instrumental = vocals + residual ambience
    i.e. exactly the original mix with the instrumental estimate
    subtracted. Nothing ever passes through a speech-enhancement model,
    so stylized anime voice acting cannot be distorted; ambience (footsteps,
    room tone, SFX) is preserved because demucs puts it in the vocals stem
    or in the residual difference.

    `full_wav` / `stems_dir` allow reusing a previously demuxed wav and an
    existing demucs output dir (resumable runs skip the ~10-20 min demucs
    pass when the stems are already on disk).
    """
    workdir = workdir or (OUTPUT_DIR / "work")
    workdir.mkdir(parents=True, exist_ok=True)

    info = probe(src)
    auds = audio_streams(info)
    if not auds:
        raise RuntimeError(f"No audio streams in {src}")
    aidx, stream = pick_primary_audio(info, audio_index)

    if duration is None:
        duration = min(duration_of(src), 4 * 3600) - start
    if duration <= 0:
        raise RuntimeError("empty range requested")

    # 1. decode primary track to 48k stereo wav (reuse if valid)
    wav48 = full_wav or (workdir / "primary_48k.wav")
    if full_wav is None or not full_wav.is_file():
        print(f"Extracting primary audio -> {wav48.name} ({duration:.0f}s, 48kHz stereo)")
        extract_wav(src, wav48, aidx, duration, start)
    else:
        print(f"Reusing decoded audio {wav48.name}")

    # 2. demucs two-stems separation (cached/resumable)
    out_dir = stems_dir or (workdir / "karaoke")
    vocals = out_dir / "htdemucs" / wav48.stem / "vocals.wav"
    instr = out_dir / "htdemucs" / wav48.stem / "no_voices.wav"
    if vocals.is_file() and instr.is_file():
        print("Reusing existing demucs stems (karaoke)")
    else:
        print("Running demucs htdemucs two-stems separation (CPU; "
              "expect roughly realtime-ish for a 24 min episode)...")
        run([
            sys.executable, "-m", "demucs.separate",
            "-n", "htdemucs",
            "--two-stems", "vocals",
            "--device", "cpu",
            "-o", str(out_dir),
            str(wav48),
        ])
        vocals = out_dir / "htdemucs" / wav48.stem / "vocals.wav"
        instr = out_dir / "htdemucs" / wav48.stem / "no_voices.wav"
        if not (vocals.is_file() and instr.is_file()):
            raise RuntimeError("demucs did not produce expected stems")

    # 3. rebuild track: original_mix - instrumental  (peak-safe)
    import soundfile as sf
    print("Rebuilding track as (original mix - instrumental)...")
    mix, sr1 = sf.read(str(wav48), dtype="float32", always_2d=True)
    ins, sr2 = sf.read(str(instr), dtype="float32", always_2d=True)
    if sr1 != sr2:
        raise RuntimeError("sample rate mismatch between mix and instrumental")
    n = min(len(mix), len(ins))
    ch = min(mix.shape[1], ins.shape[1])
    karaoke = mix[:n, :ch] - ins[:n, :ch]
    peak = float(np.max(np.abs(karaoke)) or 1.0)
    if peak > 0.999:
        karaoke *= 0.999 / peak
    print(f"  vocal+ambience band RMS: "
          f"in={rms(mix[:n, :ch]):.4f} out={rms(karaoke):.4f}")
    karaoke_wav = workdir / "karaoke_48k.wav"
    sf.write(str(karaoke_wav), karaoke, sr1, subtype="PCM_16")

    # 4. encode
    print(f"Encoding karaoke audio -> {out_audio.name}")
    encode_aac(karaoke_wav, out_audio, None, bitrate)

    return {
        "engine": "karaoke (demucs htdemucs: original - instrumental; "
                  "voices untouched)",
        "audio_index": aidx,
        "duration": duration,
        "start": start,
        "clean_wav": str(karaoke_wav),
    }


def clean_audio(
    src: Path,
    out_audio: Path,
    audio_index: int | None = None,
    start: float = 0.0,
    duration: float | None = None,
    workdir: Path | None = None,
    bitrate: str = "192k",
) -> dict:
    """Full audio stage. Returns info dict about what was produced."""
    workdir = workdir or (OUTPUT_DIR / "work")
    workdir.mkdir(parents=True, exist_ok=True)

    info = probe(src)
    auds = audio_streams(info)
    if not auds:
        raise RuntimeError(f"No audio streams in {src}")
    aidx, stream = pick_primary_audio(info, audio_index)
    print(f"Primary audio: stream 0:a:{aidx} ({stream.get('codec_name')}, "
          f"{stream.get('channels')}ch, {stream.get('sample_rate')}Hz, "
          f"lang={stream.get('tags', {}).get('language', '?')})")

    if duration is None:
        duration = min(duration_of(src), 3 * 3600) - start
    if duration <= 0:
        raise RuntimeError("empty range requested")

    wav48 = workdir / "primary_48k.wav"
    print(f"Extracting primary audio -> {wav48.name} ({duration:.0f}s, 48kHz stereo)")
    extract_wav(src, wav48, aidx, duration, start)

    clean_wav = workdir / "clean_48k.wav"
    engine = None
    try:
        enhance_deepfilter(wav48, clean_wav)
        engine = "deepfilternet3-onnx"
    except Exception as e:
        print(f"  DeepFilterNet (ONNX) failed: {type(e).__name__}: {e}")
        try:
            import demucs  # noqa: F401
        except ImportError:
            raise
        print("  -> falling back to demucs (limitation: vocals stem keeps singing)")
        clean_wav = enhance_demucs(wav48, workdir)
        engine = "demucs-vocals (fallback, keeps singing)"

    print(f"Encoding cleaned audio -> {out_audio.name}")
    encode_aac(clean_wav, out_audio, wav48, bitrate)

    return {
        "engine": engine,
        "audio_index": aidx,
        "duration": duration,
        "start": start,
        "clean_wav": str(clean_wav),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Halal Cut audio stage")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=None, help="output m4a/aac file")
    ap.add_argument("--audio-index", type=int, default=None,
                    help="index among audio streams to treat as primary dialogue")
    args = ap.parse_args()

    src = Path(args.input)
    ensure = OUTPUT_DIR / "clean_audio.m4a"
    out_audio = Path(args.output) if args.output else ensure
    out_audio.parent.mkdir(parents=True, exist_ok=True)

    res = clean_audio(src, out_audio, args.audio_index)
    print("DONE:", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
