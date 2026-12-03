"""Halal Cut - remove music from audio, blur ONLY women, remux everything.

Usage:
  python halal_cut.py --input movie.mkv --output movie.halal.mkv
  python halal_cut.py --input movie.mkv --test-clip 120     # first 2 min only

Stages:
  1. audio_clean : DeepFilterNet3 (ONNX) speech enhancement on the primary
                   dialogue track (music/ambience suppressed).
                   Fallback: demucs vocals stem (documented limitation).
  2. video_blur  : YOLO person detection + deepface gender voting.
                   WOMEN-ONLY, FAIL-OPEN: a person is blurred only if their
                   track has a confident Woman majority (>= 3 votes,
                   >= 60% Woman). Errors/uncertainty => NO blur, so men are
                   never blurred. Per-track audit JSON is written next to
                   the blurred video.
  3. mux_final   : blurred video + clean audio + original subtitles,
                   chapters, extra audio tracks, font attachments -> .mkv

Quality profiles (--quality) — default **balanced** + **sparse** schedule:
  fast     : yolo11n, imgsz 480, hevc_qsv
  balanced : yolo11s, imgsz 640, hevc_qsv  (default)
  max/ultra: heavier models (use with --schedule dense only if you accept
             multi-hour runs). Prefer sparse schedule (default) always.

Sparse schedule (default): scene-cut detect, skip ~2s when no woman, reuse
blur boxes while motion is low. See OPTIMIZATIONS.md for drawbacks.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from common import OUTPUT_DIR, WORKSPACE, ffmpeg, probe, run

PY = sys.executable

PROFILES = {
    "fast":     {"yolo": "yolo11n.pt", "detect_every": 5, "imgsz": 480,
                 "encoder": "auto",  "crf": 26, "preset": "veryfast",
                 "audio_bitrate": "192k"},
    "balanced": {"yolo": "yolo11s.pt", "detect_every": 2, "imgsz": 640,
                 "encoder": "auto",  "crf": 24, "preset": "medium",
                 "audio_bitrate": "192k"},
    "max":      {"yolo": "yolo11m.pt", "detect_every": 1, "imgsz": 768,
                 "encoder": "auto",  "crf": 22, "preset": "medium",
                 "audio_bitrate": "256k"},   # QSV x265: ~200+ fps on Iris Xe
    "ultra":    {"yolo": "yolo11m.pt", "detect_every": 1, "imgsz": 768,
                 "encoder": "x265",  "crf": 18, "preset": "veryfast",
                 "audio_bitrate": "256k"},   # software x265: stable preset only
                                             # ('slow' OOM-crashes with YOLO on 16GB)
}


def make_test_clip(src: Path, seconds: float, dst: Path) -> Path:
    """Cut the first N seconds (stream copy where possible)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        return dst
    print(f"Preparing test clip: first {seconds:.0f}s -> {dst.name}")
    run([str(ffmpeg()), "-y", "-v", "error", "-i", str(src),
         "-t", f"{seconds:.3f}", "-c", "copy", str(dst)])
    return dst


def detect_style(src: Path) -> str:
    """Cheap anime vs live-action detection: run the anime face detector on
    ~5 sampled frames. Anime faces found => anime; zero anime faces over
    several samples => live. (Live-action frames essentially never trigger
    the anime-face detector; anime frames frequently do - measured on
    HAIKUWI (12 hits/4 frames) vs ToS/Peach (0 hits)."""
    import cv2

    from anime_models import AnimeFaceDetector

    cap = cv2.VideoCapture(str(src))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    det = AnimeFaceDetector(conf=0.30, imgsz=640)
    hits = 0
    samples = 0
    for q in (0.3, 0.45, 0.6, 0.75, 0.9):
        if n:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * q))
        ok, frame = cap.read()
        if not ok:
            continue
        samples += 1
        hits += len(det.detect(cv2.resize(frame, (640, 640))))
    cap.release()
    style = "anime" if hits >= 3 else "live"
    print(f"Style auto-detection: {hits} anime faces in {samples} samples "
          f"-> {style}")
    return style


def _last_progress_line(log: Path) -> str:
    """Most recent tqdm / status line of the video log (for live echo)."""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 4096))
            txt = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    parts = [p.strip() for p in txt.replace("\r", "\n").split("\n")
             if p.strip()]
    return parts[-1][:160] if parts else ""


def main() -> int:
    from common import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(
        description="Halal Cut: music-free audio + women blurred, remuxed mkv")
    ap.add_argument("--input", "-i", required=True, help="source movie file")
    ap.add_argument("--output", "-o", default=None,
                    help="final mkv (default: output/<input>.halal.mkv)")
    ap.add_argument("--quality", choices=list(PROFILES), default="balanced",
                    help="fast | balanced | max | ultra (default: balanced)")
    ap.add_argument("--schedule", choices=["sparse", "dense"], default="sparse",
                    help="sparse=scene/2s-skip/box-reuse (default); dense=legacy slow")
    ap.add_argument("--audio-index", type=int, default=None,
                    help="which audio stream (among audio streams) is the dialogue track")
    ap.add_argument("--skip-audio", action="store_true")
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument("--detect-every", type=int, default=None,
                    help="override profile: dense schedule only")
    ap.add_argument("--blur-strength", type=int, default=None,
                    help="default: video_blur DEFAULT_BLUR_STRENGTH (71, strong)")
    ap.add_argument("--blur-mode", choices=["gauss", "pixel"], default="gauss")
    ap.add_argument("--focus-mode", choices=["auto", "on", "off"], default="off",
                    help="crowd scenes: blur ALL people except the principal "
                         "few (kills flicker); auto enables itself in dense "
                         "crowd windows")
    ap.add_argument("--gender-mode", choices=["auto", "all", "none"], default="auto",
                    help="auto = women-only voting (default); all/none = debug only")
    ap.add_argument("--gender-threshold", type=float, default=0.90)
    ap.add_argument("--style", choices=["auto", "live", "anime"], default="auto",
                    help="auto = detect anime vs live-action from sample frames")
    ap.add_argument("--audio-mode", choices=["auto", "df3", "karaoke"], default="auto",
                    help="karaoke = demucs: original minus instrumental, voices "
                         "never processed (default for anime); "
                         "df3 = DeepFilterNet3 speech enhancement (live default); "
                         "auto = karaoke for anime, df3 for live-action")
    ap.add_argument("--anime-body-width-scale", type=float, default=1.9)
    ap.add_argument("--anime-body-height-scale", type=float, default=3.4)
    ap.add_argument("--anime-body-fusion", action="store_true",
                    help="anime: fuse face gender with body signals "
                         "(long-hair heuristic; see anime_models.py)")
    ap.add_argument("--test-clip", type=float, default=None,
                    help="only process the first N seconds (quick validation)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep intermediate files in output/work")
    ap.add_argument("--no-cleanup", action="store_true",
                    help="skip post-detect Woman reconfirm cleanup (default: on)")
    ap.add_argument("--keep-other-audio", action="store_true",
                    help="also mux the ORIGINAL other audio tracks (other "
                         "languages/commentary - these still contain music)")
    ap.add_argument("--accel", choices=["auto", "gpu", "cpu", "cuda", "mps", "off"],
                    default=None,
                    help="model acceleration: auto = Intel iGPU via OpenVINO "
                         "when available (default); off = legacy CPU path")
    ap.add_argument("--music-gaps", choices=["mute", "keep"], default="mute",
                    help="karaoke audio between dialogue: mute = complete "
                         "silence when nobody is talking (default); keep = "
                         "previous reduced-music behaviour")
    ap.add_argument("--workers", default="auto",
                    help="parallel detection devices: auto (Iris Xe + CPU when "
                         "an Intel GPU is present), 'gpu,cpu', 'gpu', '1' "
                         "(single pass)")
    ap.add_argument("--resume", action="store_true",
                    help="reuse the saved detection checkpoint when the input "
                         "and settings match (skips the slowest stage)")
    args = ap.parse_args()
    if args.accel:
        os.environ["HALAL_ACCEL"] = args.accel
    os.environ["HALAL_MUSIC_GAPS"] = args.music_gaps

    prof = PROFILES[args.quality]
    detect_every = args.detect_every or prof["detect_every"]
    if args.blur_strength is None:
        from video_blur import DEFAULT_BLUR_STRENGTH
        args.blur_strength = DEFAULT_BLUR_STRENGTH
    if args.quality in ("max", "ultra"):
        # robustness-first defaults for the 'max' profile (recall priority):
        #  * detected women stay locked slightly longer through occlusion
        #  * dense FG sampling: more women found per scene (max covers cost)
        os.environ.setdefault("HALAL_HOLD_MISSES", "24")
        os.environ.setdefault("HALAL_ACTIVE_RESAMPLE_SEC", "0.35")

    src = Path(args.input).resolve()
    if not src.is_file():
        print(f"Input not found: {src}")
        return 1

    # ---------------- style selection
    if args.style == "auto":
        style = detect_style(src)
    else:
        style = args.style
        print(f"Style: {style} (forced)")

    print(f"Quality profile: {args.quality} "
          f"({prof['yolo']}, detect-every {detect_every}, imgsz {prof['imgsz']}, "
          f"encoder={'qsv-auto' if prof['encoder'] == 'auto' else 'libx265'}, "
          f"crf {prof['crf']}, audio {prof['audio_bitrate']})")

    t0 = time.time()
    work = OUTPUT_DIR / "work"
    work.mkdir(parents=True, exist_ok=True)
    stem = src.stem

    if args.test_clip:
        src = make_test_clip(Path(args.input).resolve(), args.test_clip,
                             OUTPUT_DIR / "work" / f"{stem}.test{int(args.test_clip)}{src.suffix}")
        stem = src.stem

    # ---------------- stage 2 (started first): video, in its own process
    # The video stage (Iris Xe + CPU) and the audio stage (CPU: demucs,
    # VAD, DF3) run AT THE SAME TIME; video output goes to a log file and
    # its progress is echoed here while/after audio runs.
    blurred = work / f"{stem}.blurred.mkv"
    audit_json = work / f"{stem}.audit.json"
    video_proc = None
    video_log = work / f"{stem}.video.log"
    if not args.skip_video:
        cmd = [PY, "-u", str(WORKSPACE / "video_blur.py"),
               "--input", str(src), "--output", str(blurred),
               "--audit-json", str(audit_json),
               "--detect-every", str(detect_every),
               "--schedule", args.schedule,
               "--imgsz", str(prof["imgsz"]),
               "--yolo-weights", prof["yolo"],
               "--blur-strength", str(args.blur_strength),
               "--blur-mode", args.blur_mode,
               "--gender-mode", args.gender_mode,
               "--gender-threshold", str(args.gender_threshold),
               "--style", style,
               "--anime-body-width-scale", str(args.anime_body_width_scale),
               "--anime-body-height-scale", str(args.anime_body_height_scale),
               "--detect-workers", args.workers]
        if args.anime_body_fusion and style == "anime":
            cmd += ["--anime-body-fusion"]
        if args.no_cleanup:
            cmd += ["--no-cleanup"]
        if args.resume:
            cmd += ["--reuse-detect"]
        cmd += ["--focus-mode", args.focus_mode,
                "--encoder", prof["encoder"],
                "--crf", str(prof["crf"]),
                "--preset", prof["preset"]]
        if args.test_clip:
            cmd += ["--max-seconds", str(args.test_clip)]
        print("\n=== Stage 2/3: video (detect + gender + blur) — running in "
              f"parallel with audio; log: {video_log} ===")
        print("+ " + " ".join(cmd))
        vlog = open(video_log, "w", encoding="utf-8")
        video_proc = subprocess.Popen(
            cmd, stdout=vlog, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    else:
        print("Skipping video stage (--skip-video): copying original video stream")
        run([str(ffmpeg()), "-y", "-v", "error", "-i", str(src),
             "-map", "0:v:0", "-c", "copy", "-an", str(blurred)])

    # ---------------- stage 1: audio (in this process, alongside video)
    clean_audio = work / f"{stem}.clean.m4a"
    engine = "skipped"
    t_a0 = time.time()
    if not args.skip_audio:
        # resolve audio mode: karaoke is the default for anime (DF3 is tuned
        # for real speech and distorts stylized anime voice acting)
        if args.audio_mode == "auto":
            audio_mode = "karaoke" if style == "anime" else "df3"
        else:
            audio_mode = args.audio_mode
        print(f"\n=== Stage 1/3: audio (mode: {audio_mode}) ===")
        import audio_clean
        clean_fn = (audio_clean.clean_audio_karaoke if audio_mode == "karaoke"
                    else audio_clean.clean_audio)
        full_wav = work / f"{src.stem}_full48k.wav"
        karaoke_kw = ({"full_wav": full_wav, "stems_dir": work / "karaoke"}
                      if audio_mode == "karaoke" else {})
        try:
            res = clean_fn(
                src, clean_audio,
                audio_index=args.audio_index,
                duration=None,
                workdir=work,
                bitrate=prof["audio_bitrate"],
                **karaoke_kw,
            )
        except BaseException:
            if video_proc is not None:
                video_proc.terminate()
            raise
        engine = res["engine"]
        print(f"Audio engine: {engine} ({time.time() - t_a0:.0f}s)")
    else:
        print("Skipping audio stage (--skip-audio)")
        if not clean_audio.is_file():
            run([str(ffmpeg()), "-y", "-v", "error", "-i", str(src),
                 "-map", "0:a:0", "-c:a", "aac", "-b:a", prof["audio_bitrate"],
                 str(clean_audio)])

    if video_proc is not None:
        print("\nWaiting for the video stage (progress from its log):")
        last = ""
        while video_proc.poll() is None:
            line = _last_progress_line(video_log)
            if line and line != last:
                print("  " + line, flush=True)
                last = line
            time.sleep(15)
        vlog.close()
        tail = video_log.read_text(encoding="utf-8", errors="replace")
        for ln in tail.splitlines():
            if any(k in ln for k in ("Decided blur", "Cleanup kept",
                                     "Front recall", "Salvage:", "Focus mode", "Man guard",
                                     "blurs applied", "Parallel detect done",
                                     "WARNING", "Model acceleration")):
                print("  " + ln.strip())
        if video_proc.returncode != 0:
            print(tail[-3000:])
            raise SystemExit(f"video stage failed (exit {video_proc.returncode}); "
                             f"log: {video_log}")

    # ---------------- stage 3: mux
    print("\n=== Stage 3/3: mux ===")
    final = Path(args.output) if args.output else (
        OUTPUT_DIR / f"{stem}.halal.mkv")
    final.parent.mkdir(parents=True, exist_ok=True)
    import mux_final
    mux_final.mux(blurred, clean_audio, src, final, args.audio_index,
                  keep_other_audio=args.keep_other_audio)

    # copy the audit JSON next to the final output too
    import shutil
    if audit_json.is_file():
        shutil.copy2(audit_json, final.with_suffix(".audit.json"))

    # ---------------- cleanup
    if not args.keep_work:
        blurred.unlink(missing_ok=True)
        if not args.skip_audio:
            clean_audio.unlink(missing_ok=True)

    dt = time.time() - t0
    dur = args.test_clip or 0
    try:
        if not dur:
            from common import duration_of
            dur = duration_of(final)
    except Exception:
        pass
    print(f"\nDone in {dt/60:.1f} min -> {final}")
    if dur:
        print(f"Throughput: {dur / max(dt, 1):.2f}x realtime "
              f"({dur / 60:.1f} min of video in {dt / 60:.1f} min)")
    print("Audio engine used:", engine)
    print("Audit JSON:", final.with_suffix(".audit.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
