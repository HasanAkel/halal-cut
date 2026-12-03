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

Karaoke dialogue fix v2 (VAD-GATED, music scenes were still crushing speech):
  - Silero VAD (local, `silero-vad` pip pkg) finds speech regions in the mix.
  * speech regions: `vocals + 0.12*instrumental` (vocals dominant; instrumental
    only lightly ducked in, nothing subtracted from the voice; was 0.22 —
    user round 3: "making the music a little quieter")
  * music-only regions: flat karaoke as before
    (`0.65*(mix - 0.82*instr) + 0.35*vocals`)
  - crossfaded by a ~0.4 s smoothed mask; dialogue loudness-match
    (speech-region RMS -> vocals x HALAL_DIALOGUE_BOOST) + tanh soft limit.
  Env knobs: HALAL_VAD_GATED (1=on default, 0=legacy flat),
  HALAL_VAD_THRESH, HALAL_SPEECH_INSTR_DUCK, HALAL_KARAOKE_SUBTRACT,
  HALAL_KARAOKE_VOCAL_BLEND, HALAL_DIALOGUE_BOOST.
  See speech_vad.py for the gating math.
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
    """Decode primary audio stream to 48kHz stereo s16 wav.

    Written to a .part file and renamed on success, so a crash mid-decode
    never leaves a truncated wav that a later run would reuse as cached."""
    tmp = wav48.with_name(wav48.stem + ".part.wav")
    cmd = [
        str(ffmpeg()), "-y", "-v", "error",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        "-i", str(src),
        "-map", f"0:a:{aidx}",
        "-vn", "-sn", "-dn",
        "-ac", "2", "-ar", "48000",
        "-c:a", "pcm_s16le",
        str(tmp),
    ]
    try:
        run(cmd)
        os.replace(tmp, wav48)
    finally:
        tmp.unlink(missing_ok=True)


def _write_wav_atomic(path: Path, data: np.ndarray, sr: int) -> None:
    import soundfile as sf
    tmp = path.with_name(path.stem + ".part.wav")
    try:
        sf.write(str(tmp), data, sr, subtype="PCM_16")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)



def _demucs_device() -> str:
    """demucs on an NVIDIA GPU when present (several x faster), else CPU.
    (Apple MPS is left on CPU: demucs' MPS support is incomplete.)"""
    try:
        import torch
        if os.environ.get("HALAL_ACCEL", "auto").lower() not in ("off", "cpu")                 and torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"

def _resampled_stem(stem: Path, sr: int) -> Path:
    """`stem` at sample rate `sr` (demucs writes 44.1 kHz): converted ONCE
    by ffmpeg (soxr) next to the stem and cached; streamed, never loaded
    whole into memory."""
    import soundfile as sf
    if sf.info(str(stem)).samplerate == sr:
        return stem
    out = stem.with_name(f"{stem.stem}_{sr // 1000}k.wav")
    if out.is_file() and abs(sf.info(str(out)).duration
                             - sf.info(str(stem)).duration) < 0.5:
        return out
    print(f"  resampling {stem.name} -> {sr} Hz (ffmpeg soxr)")
    tmp = out.with_name(out.stem + ".part.wav")
    try:
        try:
            run([str(ffmpeg()), "-y", "-v", "error", "-i", str(stem),
                 "-af", f"aresample={sr}:resampler=soxr", "-c:a", "pcm_s24le",
                 str(tmp)])
        except subprocess.CalledProcessError:
            run([str(ffmpeg()), "-y", "-v", "error", "-i", str(stem),
                 "-ar", str(sr), "-c:a", "pcm_s24le", str(tmp)])
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def enhance_deepfilter(wav_in: Path, wav_out: Path) -> None:
    """DeepFilterNet3 speech enhancement via ONNX Runtime (deepfilter-stream).

    Primary engine: pure pip install (onnxruntime), no Rust toolchain and no
    torch needed. Streaming inference with per-channel state, processed in
    blocks so even multi-hour movies stay memory-friendly. The ~13 MB ONNX
    model downloads once and is cached by the package.

    NOTE: the deepfilter_stream model module is patched to fast_ort before
    use - onnxruntime's own executor is pathologically slow on this machine
    (~10-80 s/run); cv2.dnn executes the same graph in milliseconds. The
    first fast_ort run is numerically cross-checked against real ort once.
    """
    import soundfile as sf

    import fast_ort
    from deepfilter_stream import DeepFilterModel
    import deepfilter_stream.model as _dfm
    fast_ort.patch(_dfm)     # BEFORE constructing DeepFilterModel

    info = sf.info(str(wav_in))
    sr, nch, n = info.samplerate, info.channels, info.frames
    if sr != 48000:
        raise RuntimeError(f"expected 48 kHz input, got {sr}")
    model = DeepFilterModel()
    streams = [model.new_stream() for _ in range(nch)]
    block = 60 * sr  # 60 s blocks, read from disk one at a time
    print(f"  DeepFilterNet3 (ONNX): {n / sr:.0f}s, {nch}ch, block={block // sr}s")
    done = 0
    with sf.SoundFile(str(wav_out), "w", samplerate=sr, channels=nch,
                      subtype="PCM_16") as f, sf.SoundFile(str(wav_in)) as fin:
        for seg in fin.blocks(blocksize=block, dtype="float32", always_2d=True):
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


def loudness_match(target: np.ndarray, reference: np.ndarray,
                   *, max_gain: float = 4.0, floor: float = 1e-4) -> np.ndarray:
    """Scale `target` so its RMS matches `reference` (capped gain).

    Keeps dialogue audible after DF3 / karaoke when music removal drops level.
    Uses soft peak control (tanh) so a few spikes don't crush the whole track
    after RMS gain — hard peak-normalize was making voices too quiet.
    """
    from speech_vad import headroom_gain, soft_limit

    r_ref = rms(reference)
    r_tgt = rms(target)
    if r_ref < floor or r_tgt < floor:
        return target
    gain = min(max_gain, r_ref / r_tgt)
    # cap the gain so only rare peaks (not the body of loud scenes) reach
    # the limiter, then soft-limit just those overs. The old
    # tanh(out / peak) divided the WHOLE track by its single loudest
    # sample, undoing the loudness match.
    gain = headroom_gain(target, gain)
    out = (target * gain).astype(np.float32)
    return soft_limit(out)



def _wav_stats(path: Path, block: int = 48000 * 30) -> tuple[float, np.ndarray]:
    """(RMS, 1/97 subsample of samples) of a wav, streamed."""
    import soundfile as sf
    ss, k, subs = 0.0, 0, []
    with sf.SoundFile(str(path)) as f:
        for b in f.blocks(blocksize=block, dtype="float32", always_2d=True):
            ss += float(np.sum(np.square(b, dtype=np.float64)))
            k += b.size
            subs.append(b[::97].ravel())
    sub = np.concatenate(subs) if subs else np.zeros(0, np.float32)
    return ((ss / k) ** 0.5 if k else 0.0), sub


def _stream_gain(src: Path, dst: Path, gain: float, mix_with: Path | None = None,
                 keep: float = 0.0, block: int = 48000 * 30) -> None:
    """dst = soft_limit(src*gain*(1-keep) + mix_with*keep), streamed.
    dst may equal src (written via a .part file, then renamed)."""
    import soundfile as sf

    from speech_vad import soft_limit
    info = sf.info(str(src))
    tmp = dst.with_name(dst.stem + ".part.wav")
    try:
        with sf.SoundFile(str(src)) as fa, sf.SoundFile(
                str(tmp), "w", samplerate=info.samplerate,
                channels=info.channels, subtype="PCM_16") as fo:
            fb = sf.SoundFile(str(mix_with)) if mix_with else None
            try:
                for a in fa.blocks(blocksize=block, dtype="float32", always_2d=True):
                    out = a * float(gain)
                    if fb is not None:
                        b = fb.read(len(a), dtype="float32", always_2d=True)
                        k = min(len(a), len(b))
                        ch = min(a.shape[1], b.shape[1])
                        out = out[:k, :ch] * (1.0 - keep) + b[:k, :ch] * keep
                    fo.write(soft_limit(out.astype(np.float32, copy=False)))
            finally:
                if fb is not None:
                    fb.close()
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def encode_aac(wav_clean: Path, out_audio: Path, wav_orig: Path | None = None,
               bitrate: str = "192k") -> None:
    """Encode cleaned wav to AAC (default 192k; --quality max uses 256k)."""
    keep = float(os.environ.get("HALAL_KEEP_AMBIENCE", "0"))
    src = wav_clean
    tmp = None
    if 0.0 < keep <= 1.0 and wav_orig is not None and wav_orig.is_file():
        import soundfile as sf
        if sf.info(str(wav_clean)).samplerate != sf.info(str(wav_orig)).samplerate:
            raise RuntimeError("sample rate mismatch during ambience blend")
        tmp = wav_clean.with_name(wav_clean.stem + ".blend.wav")
        _stream_gain(wav_clean, tmp, 1.0, mix_with=wav_orig, keep=keep)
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

    demucs htdemucs separates the mix into `vocals` and `no_vocals`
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
    # every cache file is keyed by the input, so a second movie can never
    # pick up the first movie's wav / stems / speech mask
    wav48 = full_wav or (workdir / f"{src.stem}_primary48k.wav")
    # only an explicitly passed full_wav is trusted as a cache (the default
    # path may hold a different start/duration from an earlier run)
    if full_wav is None or not full_wav.is_file():
        print(f"Extracting primary audio -> {wav48.name} ({duration:.0f}s, 48kHz stereo)")
        extract_wav(src, wav48, aidx, duration, start)
    else:
        print(f"Reusing decoded audio {wav48.name}")

    # 2. demucs two-stems separation (cached/resumable)
    out_dir = stems_dir or (workdir / "karaoke")
    # demucs --two-stems vocals writes vocals.wav + no_vocals.wav
    vocals = out_dir / "htdemucs" / wav48.stem / "vocals.wav"
    instr = out_dir / "htdemucs" / wav48.stem / "no_vocals.wav"
    if vocals.is_file() and instr.is_file():
        print("Reusing existing demucs stems (karaoke)")
    else:
        print("Running demucs htdemucs two-stems separation (CPU; "
              "expect roughly realtime-ish for a 24 min episode)...")
        run([
            sys.executable, "-m", "demucs.separate",
            "-n", "htdemucs",
            "--two-stems", "vocals",
            "--device", _demucs_device(),
            "-o", str(out_dir),
            str(wav48),
        ])
        vocals = out_dir / "htdemucs" / wav48.stem / "vocals.wav"
        instr = out_dir / "htdemucs" / wav48.stem / "no_vocals.wav"
        if not (vocals.is_file() and instr.is_file()):
            raise RuntimeError("demucs did not produce expected stems")

    # 3. rebuild track. VAD-GATED (default): Silero VAD finds speech regions;
    #    in speech the vocals stem stays DOMINANT (light ducked instrumental),
    #    in music-only regions the old soft karaoke subtract still applies.
    #    Legacy flat path: residual = mix - alpha*instr, blended with vocals.
    #    Everything is STREAMED in blocks (constant memory): a 2 h film no
    #    longer needs ~15 GB of float arrays.
    import soundfile as sf

    import speech_vad

    sr1 = sf.info(str(wav48)).samplerate
    instr = _resampled_stem(instr, sr1)
    vocals = _resampled_stem(vocals, sr1)
    n = min(sf.info(str(p)).frames for p in (wav48, instr, vocals))

    alpha = min(1.0, max(0.0, float(os.environ.get("HALAL_KARAOKE_SUBTRACT", "0.82"))))
    vblend = min(1.0, max(0.0, float(os.environ.get("HALAL_KARAOKE_VOCAL_BLEND", "0.35"))))
    dlg_boost = min(2.0, max(1.0, float(os.environ.get("HALAL_DIALOGUE_BOOST", "1.50"))))

    vad_gated = os.environ.get("HALAL_VAD_GATED", "1") not in ("0", "false", "False")
    mask_path = workdir / f"{wav48.stem}.speech_mask16k.npy"
    qa_windows = [(55, 65), (75, 85), (115, 125), (135, 145), (30, 40)]
    mask16 = None
    if vad_gated:
        if mask_path.is_file():
            cached = np.load(str(mask_path))
            # a mask whose length disagrees with this audio belongs to a
            # different/partial decode -> recompute (it used to silently
            # truncate the rebuilt track to the mask's length)
            if abs(len(cached) * 3 - n) <= sr1:
                mask16 = cached
                print("Reusing cached VAD speech mask")
            else:
                print(f"Cached VAD mask length {len(cached)}x3 != audio {n} "
                      f"-> recomputing")
        if mask16 is None:
            print("Silero VAD: scanning mix + vocals stem for speech...")
            mask16 = speech_vad.speech_mask_16k(wav48, vocals_wav=vocals)
            tmp_mask = mask_path.with_name(mask_path.stem + ".part.npy")
            try:
                np.save(str(tmp_mask), mask16)
                os.replace(tmp_mask, mask_path)
            except Exception:
                tmp_mask.unlink(missing_ok=True)
        pct = 100.0 * float(np.mean(mask16 > 0.5))
        print(f"  speech detected in {pct:.1f}% of the audio")
        engine_desc = (f"karaoke VAD-gated (speech: vocals+"
                       f"{speech_vad.SPEECH_INSTR_DUCK:.2f}*instr; "
                       f"music: mix-{alpha:.2f}*instr+{vblend:.2f}*vocals; "
                       f"loudness-matched x{dlg_boost:.2f})")
    else:
        print(f"Rebuilding flat karaoke (subtract={alpha:.2f}, "
              f"vocals_blend={vblend:.2f}; VAD gating disabled)...")
        engine_desc = (f"karaoke flat (mix - {alpha:.2f}*instr + "
                       f"{vblend:.2f}*vocals; loudness-matched)")
    karaoke_wav = workdir / f"{wav48.stem}.karaoke48k.wav"
    # HALAL_MUSIC_GAPS: mute (default) = silence whenever nobody speaks;
    # keep = previous behaviour (reduced music between dialogue)
    gaps = os.environ.get("HALAL_MUSIC_GAPS", "mute").strip().lower()
    mode = "flat" if not vad_gated else ("mute" if gaps == "mute" else "vad")
    if mode == "mute":
        engine_desc = engine_desc.replace(
            f"music: mix-{alpha:.2f}*instr+{vblend:.2f}*vocals",
            "no speech: SILENT")
    m = speech_vad.rebuild_stream(wav48, instr, vocals, mask16, karaoke_wav,
                                  mode=mode)
    print(f"  rebuild ({m.get('mode')}): {m}")

    if vad_gated:
        try:
            print("  speech-band RMS at QA windows (mix / vocals / output):")
            rep = speech_vad.window_report(
                {"vocals": vocals, "mix": wav48, "out": karaoke_wav},
                qa_windows, mask16, speech_vad.MASK_SR)
            for k, row in rep.items():
                print(f"    {k}: {row}")
            import json as _json
            (workdir / f"{wav48.stem}.karaoke_vad_qa.json").write_text(
                _json.dumps({"rebuild": m, "windows": rep}, indent=2),
                encoding="utf-8")
        except Exception as e:
            print(f"  window report skipped: {type(e).__name__}: {e}")

    # 4. encode
    print(f"Encoding karaoke audio -> {out_audio.name}")
    encode_aac(karaoke_wav, out_audio, None, bitrate)

    return {
        "engine": engine_desc,
        "audio_index": aidx,
        "duration": duration,
        "start": start,
        "clean_wav": str(karaoke_wav),
        "karaoke_subtract": alpha,
        "karaoke_vocal_blend": vblend,
        "vad_gated": bool(vad_gated),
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

    wav48 = workdir / f"{src.stem}_primary48k.wav"
    print(f"Extracting primary audio -> {wav48.name} ({duration:.0f}s, 48kHz stereo)")
    extract_wav(src, wav48, aidx, duration, start)

    clean_wav = workdir / f"{src.stem}_clean48k.wav"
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

    # Loudness-match DF3/demucs output to original so dialogue isn't crushed
    # in music-heavy scenes (enhancement often drops overall level).
    try:
        from speech_vad import headroom_gain
        r_in, _ = _wav_stats(wav48)
        r_en, sub = _wav_stats(clean_wav)
        if r_in > 1e-4 and r_en > 1e-4:
            gain = headroom_gain(sub, min(3.5, r_in / r_en))
            _stream_gain(clean_wav, clean_wav, gain)
            print(f"  loudness match RMS: in={r_in:.4f} enhanced={r_en:.4f} "
                  f"gain={gain:.2f}")
    except Exception as e:
        print(f"  loudness match skipped: {type(e).__name__}: {e}")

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
