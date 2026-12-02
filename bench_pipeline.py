"""Benchmark the full Halal Cut pipeline on the selected clips.

For every clip in the bench manifest (or a --clips glob):
  1. style auto-detect (timed)
  2. audio stage  (audio_clean.clean_audio -> DF3 ONNX or karaoke) (timed)
  3. video stage  (video_blur.py subprocess, same params as halal_cut)
                  (timed)
  4. mux stage    (mux_final.mux) (timed)

Writes output/bench/timings.json with per-clip, per-stage seconds + track
counts, prints a table at the end. Designed for 20 s clips at --quality fast
(a movie-length run would take hours; profiles differ only in sampling).

Usage:
  python bench_pipeline.py --manifest output/bench/clips_manifest.json
  python bench_pipeline.py --clips "output/bench/clips/*.mp4" --quality fast
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

from common import WORKSPACE, run

PY = sys.executable


def bench_clip(clip: Path, work: Path, out_dir: Path, quality: str,
               profile: dict) -> dict:
    """Run the 3-stage pipeline on one clip, timing every stage."""
    stem = clip.stem
    w = work / stem
    w.mkdir(parents=True, exist_ok=True)
    rec: dict = {"clip": clip.name, "path": str(clip),
                 "quality": quality}

    from common import duration_of
    rec["duration_s"] = round(duration_of(clip), 2)

    # ---- stage 0: style
    import halal_cut
    t0 = time.perf_counter()
    style = halal_cut.detect_style(clip)
    rec["style"] = style
    rec["timings_s"] = {"style_detect": round(time.perf_counter() - t0, 2)}

    # ---- stage 1: audio
    import audio_clean
    clean = w / f"{stem}.clean.m4a"
    if quality == "fast":
        bitrate = "192k"
    else:
        bitrate = "256k"
    t0 = time.perf_counter()
    res = audio_clean.clean_audio(clip, clean, duration=None, workdir=w,
                                  bitrate=bitrate)
    rec["timings_s"]["audio"] = round(time.perf_counter() - t0, 2)
    rec["audio_engine"] = res["engine"]

    # ---- stage 2: video
    blurred = w / f"{stem}.blurred.mkv"
    audit = w / f"{stem}.audit.json"
    t0 = time.perf_counter()
    cmd = [PY, str(WORKSPACE / "video_blur.py"),
           "--input", str(clip), "--output", str(blurred),
           "--audit-json", str(audit),
           "--detect-every", str(profile["detect_every"]),
           "--imgsz", str(profile["imgsz"]),
           "--yolo-weights", profile["yolo"],
           "--blur-strength", "41",
           "--blur-mode", "gauss",
           "--gender-mode", "auto",
           "--gender-threshold", "0.80",
           "--style", style,
           "--anime-body-width-scale", "1.9",
           "--anime-body-height-scale", "3.4",
           "--encoder", "auto",
           "--crf", str(profile["crf"]),
           "--preset", "veryfast"]
    run(cmd)
    rec["timings_s"]["video"] = round(time.perf_counter() - t0, 2)

    # ---- stage 3: mux
    final = out_dir / "final" / f"{stem}.halal.mkv"
    final.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    import mux_final
    mux_final.mux(blurred, clean, clip, final, None)
    rec["timings_s"]["mux"] = round(time.perf_counter() - t0, 2)

    # audit stats
    if audit.is_file():
        doc = json.load(open(audit, encoding="utf-8"))
        tracks = doc.get("tracks", [])
        rec["tracks"] = len(tracks)
        rec["blurred"] = sum(1 for t in tracks
                             if t["decision"].startswith("blur"))
        rec["audit"] = str(audit)
    rec["timings_s"]["total"] = round(
        sum(rec["timings_s"].values()), 2)
    rec["final"] = str(final)

    # keep workdir small: drop intermediates
    blurred.unlink(missing_ok=True)
    clean.unlink(missing_ok=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Time the pipeline on each benchmark clip")
    src_g = ap.add_mutually_exclusive_group(required=True)
    src_g.add_argument("--manifest", default=None,
                       help="clips_manifest.json from clip_selector")
    src_g.add_argument("--clips", default=None,
                       help='glob like "output/bench/clips/*.mp4"')
    ap.add_argument("--out", default=str(WORKSPACE / "output" / "bench"))
    ap.add_argument("--quality", choices=["fast", "balanced", "max"],
                    default="fast",
                    help="detection profile for the bench (default fast)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    clips: list[Path] = []
    if args.manifest:
        mpath = args.manifest
        man = json.load(open(mpath, encoding="utf-8"))
        clips = [Path(c["file"]) for c in man["clips"]]
    else:
        pat = args.clips
        clips = [Path(p) for p in sorted(glob.glob(pat))]

    clips = [c for c in clips if c.is_file()]
    if not clips:
        print("No clips found")
        return 1

    profiles = {
        "fast":     {"yolo": "yolo11n.pt", "detect_every": 5, "imgsz": 480, "crf": 26},
        "balanced": {"yolo": "yolo11s.pt", "detect_every": 2, "imgsz": 640, "crf": 24},
        "max":      {"yolo": "yolo11m.pt", "detect_every": 1, "imgsz": 768, "crf": 22},
    }
    prof = profiles[args.quality]
    work = out_dir / "work"

    doc_path = out_dir / "timings.json"
    doc = {"runs": {}}
    if doc_path.is_file():
        try:
            old = json.load(open(doc_path, encoding="utf-8"))
            if "runs" in old:
                doc = old
        except Exception:
            pass
    run_doc = {"quality": args.quality, "clips": []}
    if args.quality in doc["runs"]:
        run_doc = doc["runs"][args.quality]
    done = {c["clip"] for c in run_doc["clips"]}

    print(f"Benchmarking {len(clips)} clips at quality={args.quality}")
    for i, clip in enumerate(clips, 1):
        if clip.name in done:
            print(f"[{i}/{len(clips)}] {clip.name} already benched, skipping")
            continue
        print(f"\n[{i}/{len(clips)}] === {clip.name} ===")
        try:
            rec = bench_clip(clip, work, out_dir, args.quality, prof)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            rec = {"clip": clip.name, "error": f"{type(e).__name__}: {e}"}
        run_doc["clips"] = [c for c in run_doc["clips"]
                            if c["clip"] != rec["clip"]]
        run_doc["clips"].append(rec)
        doc["runs"][args.quality] = run_doc
        with open(doc_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
        t = rec.get("timings_s", {})
        print(f"  -> {t.get('total', '?')}s "
              f"(audio {t.get('audio', '?')}s, video {t.get('video', '?')}s, "
              f"mux {t.get('mux', '?')}s), "
              f"tracks={rec.get('tracks', '?')} blurred={rec.get('blurred', '?')}")

    # summary tables (one per run)
    for q, rd in sorted(doc["runs"].items()):
        print(f"\n================ BENCH SUMMARY ({q}) ================")
        print(f"{'clip':<28}{'style':<7}{'audio':>8}{'video':>8}{'mux':>7}"
              f"{'total':>8}  tracks/blurred")
        for c in rd["clips"]:
            t = c.get("timings_s", {})
            print(f"{c['clip']:<28}{c.get('style', '?'):<7}"
                  f"{t.get('audio', 0):>8.1f}{t.get('video', 0):>8.1f}"
                  f"{t.get('mux', 0):>7.1f}{t.get('total', 0):>8.1f}  "
                  f"{c.get('tracks', '?')}/{c.get('blurred', '?')}")
    print(f"\nTimings JSON: {doc_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
