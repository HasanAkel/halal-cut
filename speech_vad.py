"""Silero-VAD gated karaoke rebuild (local, no network calls at runtime).

Problem this fixes: the flat karaoke formula
    residual = mix - 0.82 * instrumental
    out      = (1-v) * residual + v * vocals
subtracts instrumental energy EVERYWHERE. Where demucs leaks speech into the
`no_vocals` stem (music-heavy scenes: band playing while people talk/shout),
the subtraction eats the dialogue: speech becomes inaudible/muffled.

Fix: run Silero VAD (torch Hub JIT model, cached locally after first load) on
the 48 kHz mix and build a per-sample speech mask. Then:

  * speech regions  -> vocals stem DOMINANT:
        speech_path = vocals + SPEECH_INSTR_DUCK * instrumental
      (light ducked instrumental keeps naturalness; no subtraction of voice)
  * music-only regions -> full karaoke subtract as before:
        music_path  = (1-v)*(mix - alpha*instr) + v*vocals
  * the two paths are crossfaded by the (smoothed) speech probability, so
    transitions are click-free.

After mixing, a dialogue loudness match brings the speech-region RMS up to
the vocals-stem level x HALAL_DIALOGUE_BOOST (gain ramps with the mask, then
soft tanh peak limit).

Env knobs:
  HALAL_VAD_GATED        1 (default) = VAD gating on, 0 = legacy flat karaoke
  HALAL_VAD_THRESH       speech prob threshold (default 0.5)
  HALAL_VAD_MIN_SPEECH   min speech chunk ms (default 250)
  HALAL_SPEECH_INSTR_DUCK instrumental level kept under speech (default 0.12,
                          was 0.22 — user round 3: music a little quieter)

Everything runs on CPU, ~realtime or faster; model weights are bundled with
the silero-vad pip package (no download).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

SPEECH_INSTR_DUCK = 0.12   # instrumental kept under speech (was 0.22; user
                           # round 3: "making the music a little quieter")
VAD_SMOOTH_SEC = 0.40      # crossfade width between speech/music paths
MUTE_HANGOVER_SEC = 0.30   # mute mode: speech mask widened this much per side
LEGACY_SUBTRACT = 0.82     # flat-path alpha (unchanged behavior)
LEGACY_VOCAL_BLEND = 0.35


def _vad_probs_16k(mono16: np.ndarray) -> np.ndarray:
    """Silero VAD probability per 512-sample window @16 kHz."""
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad()
    win = 512
    nwin = max(1, len(mono16) // win)
    probs = np.zeros(nwin, dtype=np.float32)
    reset_every = (30 * 16000) // win   # official reset cadence: every ~30 s
    for i in range(nwin):
        chunk = mono16[i * win:(i + 1) * win]
        if len(chunk) < win:
            chunk = np.pad(chunk, (0, win - len(chunk)))
        probs[i] = float(model(torch.from_numpy(chunk), 16000).item())
        if (i + 1) % reset_every == 0:
            model.reset_states()
    model.reset_states()
    return probs


MASK_SR = 16000            # speech masks are stored at 16 kHz (3x smaller
                           # than 48 kHz; a 2 h film = ~460 MB, not 1.4 GB)


def _mono16(path: Path) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 with ffmpeg (streamed;
    never loads the 48 kHz stereo file into Python)."""
    import subprocess

    from common import ffmpeg
    p = subprocess.run(
        [str(ffmpeg()), "-v", "error", "-i", str(path), "-ac", "1",
         "-ar", str(MASK_SR), "-f", "f32le", "-"],
        capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def _mask16_for_wav(path: Path, thr: float) -> np.ndarray:
    """Smoothed binary speech mask (0..1) at 16 kHz for one audio file."""
    from scipy.ndimage import uniform_filter1d

    mono16 = _mono16(path)
    probs = _vad_probs_16k(mono16)
    n16 = len(mono16)
    frac16 = np.repeat((probs >= thr).astype(np.float32), 512)[:n16]
    if len(frac16) < n16:
        frac16 = np.pad(frac16, (0, n16 - len(frac16)))
    # smooth ~VAD_SMOOTH_SEC for soft speech/music crossfades
    k = max(1, int(VAD_SMOOTH_SEC * MASK_SR))
    return uniform_filter1d(frac16, size=k).astype(np.float32)


def speech_mask_16k(wav48: Path, vocals_wav: Path | None = None) -> np.ndarray:
    """Per-sample speech fraction 0..1 at 16 kHz.

    Union of two Silero VAD passes:
      * the original mix (catches clear speech)
      * the demucs VOCALS stem (catches speech buried under music: demucs
        lifts voices out of the mix, so VAD fires on them there even when
        the mix-level VAD sees only music)
    The union is what gates the rebuild — missed speech is the failure the
    user actually hears, while a false speech region only means less music
    removal for a moment.
    """
    thr = float(os.environ.get("HALAL_VAD_THRESH", "0.5"))
    frac = _mask16_for_wav(wav48, thr)
    if vocals_wav is not None and Path(vocals_wav).is_file():
        vfrac = _mask16_for_wav(vocals_wav, thr)
        m = min(len(frac), len(vfrac))
        frac = np.clip(frac[:m] + vfrac[:m], 0.0, 1.0)
    return frac.astype(np.float32)


def mask_block(mask16: np.ndarray, start48: int, n48: int) -> np.ndarray:
    """48 kHz mask values for samples [start48, start48+n48) from a 16 kHz
    mask (nearest 16 kHz sample; the mask is smooth over 0.4 s)."""
    if len(mask16) == 0:
        return np.zeros(n48, np.float32)
    idx = (np.arange(start48, start48 + n48) // 3).clip(0, len(mask16) - 1)
    return mask16[idx]


def speech_mask_48k(wav48: Path, workdir: Path | None = None,
                    vocals_wav: Path | None = None) -> tuple[np.ndarray, int]:
    """Compatibility wrapper (QA scripts): full 48 kHz mask in memory."""
    m16 = speech_mask_16k(wav48, vocals_wav)
    return mask_block(m16, 0, len(m16) * 3), 48000


LIMIT_KNEE = 0.85     # samples below this pass through untouched
LIMIT_CEIL = 0.98     # soft-clipped overs approach (never exceed) this
HEADROOM_PCTL = 99.9  # gain is capped so this |sample| percentile <= ceil


def soft_limit(x: np.ndarray, knee: float = LIMIT_KNEE,
               ceil: float = LIMIT_CEIL) -> np.ndarray:
    """Per-sample soft-knee limiter (in place on float32).

    Only samples above `knee` are touched; they are bent smoothly towards
    `ceil` with tanh. Unlike tanh(x / global_peak) this never rescales the
    rest of the track, so one loud spike cannot make all dialogue quieter.
    """
    x = np.asarray(x, dtype=np.float32)
    over = np.abs(x) > knee
    if over.any():
        v = x[over]
        span = ceil - knee
        x[over] = np.sign(v) * (knee + span * np.tanh((np.abs(v) - knee) / span))
    return x


def headroom_gain(x: np.ndarray, gain: float, ceil: float = LIMIT_CEIL,
                  pctl: float = HEADROOM_PCTL) -> float:
    """Cap `gain` so that only the loudest ~0.1% of samples of x*gain land
    above `ceil` (they are then handled by soft_limit). Subsampled so it
    stays cheap on full-movie arrays."""
    flat = np.abs(np.asarray(x).reshape(-1)[::97])
    if flat.size == 0:
        return gain
    ref = float(np.percentile(flat, pctl))
    if ref <= 1e-6:
        return gain
    return float(min(gain, ceil / ref))


def torch_from(chunk: np.ndarray):
    import torch
    return torch.from_numpy(chunk.copy())


def band_rms(x: np.ndarray, sr: int, lo: float = 300.0, hi: float = 3800.0) -> float:
    """RMS of x inside [lo, hi] Hz band (speech intelligibility band)."""
    if x.size == 0:
        return 0.0
    spec = np.fft.rfft(x.astype(np.float64))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    band = (freqs >= lo) & (freqs <= hi)
    if not band.any():
        return 0.0
    kept = np.zeros_like(spec)
    kept[band] = spec[band]
    y = np.fft.irfft(kept, n=len(x))
    return float(np.sqrt(np.mean(np.square(y))))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def rebuild_vad_gated(
    mix: np.ndarray,
    instr: np.ndarray,
    voc: np.ndarray,
    speech_frac: np.ndarray,
    sr: int,
) -> tuple[np.ndarray, dict]:
    """Blend speech-dominant and karaoke paths by the VAD mask.

    All inputs are float32 (n, ch) at the same rate/length. Returns
    (output, metrics_dict).
    """
    n = min(len(mix), len(instr), len(voc))
    ch = min(mix.shape[1], instr.shape[1], voc.shape[1])
    mix, instr, voc = mix[:n, :ch], instr[:n, :ch], voc[:n, :ch]
    if len(speech_frac) < n:
        # never let a short mask truncate the audio: hold its last value
        speech_frac = np.pad(speech_frac, (0, n - len(speech_frac)), mode="edge")
    m = speech_frac[:n]

    alpha = float(os.environ.get("HALAL_KARAOKE_SUBTRACT", str(LEGACY_SUBTRACT)))
    v = float(os.environ.get("HALAL_KARAOKE_VOCAL_BLEND", str(LEGACY_VOCAL_BLEND)))
    duck = float(os.environ.get("HALAL_SPEECH_INSTR_DUCK", str(SPEECH_INSTR_DUCK)))

    music_path = (1.0 - v) * (mix - alpha * instr) + v * voc
    speech_path = voc + duck * instr

    out = m[:, None] * speech_path + (1.0 - m)[:, None] * music_path

    # --- dialogue loudness match: speech-region RMS -> vocals x boost -------
    # boost 1.50 (was 1.25): user round 3 wants dialogue clearly ABOVE the
    # original mix level ("dialogue louder than 100%")
    dlg_boost = float(os.environ.get("HALAL_DIALOGUE_BOOST", "1.50"))
    dlg_boost = min(2.0, max(1.0, dlg_boost))
    smask = m > 0.5
    metrics: dict = {"speech_frac_samples": int(smask.sum()),
                     "total_samples": int(n)}
    if smask.any() and smask.sum() > sr // 4:
        tgt = rms(voc[smask]) * dlg_boost
        cur = rms(out[smask])
        g = float(np.clip(tgt / max(cur, 1e-6), 0.5, 2.5))
        # keep the gain where only rare peaks of the speech regions hit
        # the limiter (never below 1.0: that would undo the dialogue match
        # that the old global tanh(out/peak) was silently undoing)
        sub = out[::97][smask[::97]]   # subsample before masking (no GB copy)
        g = max(min(g, 1.0), headroom_gain(sub, g))
        # ramp the gain with the mask so edges don't pop
        out *= (1.0 + (g - 1.0) * m)[:, None]
        metrics.update({"dialogue_gain": round(g, 3),
                        "speech_rms_before_gain": round(cur, 5),
                        "speech_rms_target": round(tgt, 5)})
    out = soft_limit(out.astype(np.float32, copy=False))
    metrics["limited_frac"] = round(
        float(np.mean(np.abs(out[::97]) > LIMIT_KNEE)), 5)
    metrics["out_rms"] = round(rms(out), 5)
    return out, metrics


def rebuild_stream(mix_wav: Path, instr_wav: Path, voc_wav: Path,
                   mask16: np.ndarray | None, out_wav: Path,
                   mode: str = "vad", block_sec: float = 30.0) -> dict:
    """Block-streamed karaoke rebuild (constant memory, any film length).

    Same math as rebuild_vad_gated, in two passes over the files:
      pass 1: speech-region RMS of vocals and of the un-gained output
              (+ a subsample for the headroom cap)
      pass 2: rebuild again, apply the mask-ramped dialogue gain, soft
              limit, write PCM16 to `out_wav` (via a .part file)
    mode="flat": legacy karaoke (no VAD) = music path everywhere with one
    global loudness match to vocals x boost (capped 3x).
    mode="mute" (default via HALAL_MUSIC_GAPS=mute): outside speech the
    output is SILENT (no residual music at all); during speech it is the
    vocals stem + a low ducked instrumental. The speech mask is widened by
    MUTE_HANGOVER_SEC on both sides first so word onsets/tails are never
    clipped, and the 0.4 s mask smoothing gives soft fades.
    All three wavs must share one sample rate (48 kHz).
    """
    import soundfile as sf

    alpha = float(os.environ.get("HALAL_KARAOKE_SUBTRACT", str(LEGACY_SUBTRACT)))
    v = float(os.environ.get("HALAL_KARAOKE_VOCAL_BLEND", str(LEGACY_VOCAL_BLEND)))
    duck = float(os.environ.get("HALAL_SPEECH_INSTR_DUCK", str(SPEECH_INSTR_DUCK)))
    dlg_boost = float(os.environ.get("HALAL_DIALOGUE_BOOST", "1.50"))
    dlg_boost = min(2.0, max(1.0, dlg_boost))
    alpha, v = min(1.0, max(0.0, alpha)), min(1.0, max(0.0, v))

    infos = [sf.info(str(p)) for p in (mix_wav, instr_wav, voc_wav)]
    sr = infos[0].samplerate
    if any(i.samplerate != sr for i in infos):
        raise RuntimeError("rebuild_stream: sample rates differ")
    n = min(i.frames for i in infos)
    ch = min(i.channels for i in infos)
    B = max(sr, int(block_sec * sr))
    flat = mode == "flat" or mask16 is None
    mute = mode == "mute" and not flat
    if mute:
        from scipy.ndimage import maximum_filter1d, uniform_filter1d
        k = max(1, int(2 * MUTE_HANGOVER_SEC * MASK_SR))
        mask16 = maximum_filter1d(mask16, size=k)
        mask16 = uniform_filter1d(mask16, size=max(1, int(0.15 * MASK_SR)))

    def blocks():
        with sf.SoundFile(str(mix_wav)) as a, sf.SoundFile(str(instr_wav)) as b, \
                sf.SoundFile(str(voc_wav)) as c:
            pos = 0
            while pos < n:
                k = min(B, n - pos)
                x = a.read(k, dtype="float32", always_2d=True)[:, :ch]
                y = b.read(k, dtype="float32", always_2d=True)[:, :ch]
                z = c.read(k, dtype="float32", always_2d=True)[:, :ch]
                kk = min(len(x), len(y), len(z))
                if kk == 0:
                    break
                m = (np.zeros(kk, np.float32) if flat
                     else mask_block(mask16, pos, kk))
                yield x[:kk], y[:kk], z[:kk], m
                pos += kk

    def build(x, y, z, m):
        music = (1.0 - v) * (x - alpha * y) + v * z
        if flat:
            return music
        speech = z + duck * y
        if mute:
            return m[:, None] * speech           # silence between speech
        return m[:, None] * speech + (1.0 - m)[:, None] * music

    # ---- pass 1: statistics
    ss_voc = ss_out = 0.0
    n_sp = 0
    ss_all_voc = ss_all_out = ss_all_mix = 0.0
    n_all = 0
    subs = []
    for x, y, z, m in blocks():
        out = build(x, y, z, m)
        ss_all_mix += float(np.sum(np.square(x, dtype=np.float64)))
        ss_all_voc += float(np.sum(np.square(z, dtype=np.float64)))
        ss_all_out += float(np.sum(np.square(out, dtype=np.float64)))
        n_all += out.size
        if flat:
            subs.append(out[::97].ravel())
        else:
            sm = m > 0.5
            if sm.any():
                ss_voc += float(np.sum(np.square(z[sm], dtype=np.float64)))
                ss_out += float(np.sum(np.square(out[sm], dtype=np.float64)))
                n_sp += int(sm.sum()) * ch
                subs.append(out[::97][sm[::97]].ravel())
    sub = np.concatenate(subs) if subs else np.zeros(0, np.float32)
    r = lambda ss, k: (ss / k) ** 0.5 if k else 0.0  # noqa: E731
    metrics: dict = {"total_samples": int(n),
                     "mode": "flat" if flat else ("mute" if mute else "vad"),
                     "rms_mix": round(r(ss_all_mix, n_all), 5),
                     "rms_vocals": round(r(ss_all_voc, n_all), 5)}
    g = 1.0
    if flat:
        tgt, cur = r(ss_all_voc, n_all) * dlg_boost, r(ss_all_out, n_all)
        if tgt > 1e-4 and cur > 1e-4:
            g = headroom_gain(sub, min(3.0, tgt / cur))
        metrics.update({"global_gain": round(g, 3)})
    elif n_sp > sr // 4:
        tgt, cur = r(ss_voc, n_sp) * dlg_boost, r(ss_out, n_sp)
        g = float(np.clip(tgt / max(cur, 1e-6), 0.5, 2.5))
        g = max(min(g, 1.0), headroom_gain(sub, g))
        metrics.update({"speech_frac_samples": int(n_sp // ch),
                        "dialogue_gain": round(g, 3),
                        "speech_rms_before_gain": round(cur, 5),
                        "speech_rms_target": round(tgt, 5)})

    # ---- pass 2: render
    tmp = out_wav.with_name(out_wav.stem + ".part.wav")
    ss_fin = 0.0
    n_lim = n_fin = 0
    try:
        with sf.SoundFile(str(tmp), "w", samplerate=sr, channels=ch,
                          subtype="PCM_16") as f:
            for x, y, z, m in blocks():
                out = build(x, y, z, m)
                if flat:
                    out *= g
                else:
                    out *= (1.0 + (g - 1.0) * m)[:, None]
                n_lim += int(np.count_nonzero(np.abs(out) > LIMIT_KNEE))
                out = soft_limit(out.astype(np.float32, copy=False))
                ss_fin += float(np.sum(np.square(out, dtype=np.float64)))
                n_fin += out.size
                f.write(out)
        os.replace(tmp, out_wav)
    finally:
        tmp.unlink(missing_ok=True)
    metrics["out_rms"] = round(r(ss_fin, n_fin), 5)
    metrics["limited_frac"] = round(n_lim / max(1, n_fin), 6)
    return metrics


def window_report(
    wav_paths: dict[str, Path],
    windows: list[tuple[float, float]],
    speech_frac: np.ndarray | None = None,
    sr: int = 48000,
) -> dict:
    """Per-window speech-band RMS for each named wav (for before/after QA).

    wav_paths: {"old_out": ..., "new_out": ..., "vocals": ..., "mix": ...}
    Returns {window_label: {name: (band_rms, speech_fraction_in_window)}}.
    """
    import soundfile as sf

    rep: dict = {}
    paths = {k: Path(p) for k, p in wav_paths.items()
             if p is not None and Path(p).is_file()}
    for (t0, t1) in windows:
        key = f"{int(t0)}-{int(t1)}s"
        row = {}
        for name, p in paths.items():
            # read ONLY the window (never the whole file: films are GBs)
            sxr = sf.info(str(p)).samplerate
            x, _ = sf.read(str(p), start=int(t0 * sxr), stop=int(t1 * sxr),
                           dtype="float32", always_2d=True)
            row[name] = round(band_rms(x.mean(axis=1), sxr), 4) if len(x) else 0.0
        if speech_frac is not None and sr:
            a, b = int(t0 * sr), min(int(t1 * sr), len(speech_frac))
            if b > a:
                row["speech_frac"] = round(float(np.mean(speech_frac[a:b])), 3)
        rep[key] = row
    return rep
