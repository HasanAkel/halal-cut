"""Find benchmark clips: N x <window>s cuts that contain music + dialogue and
men + women in the same frames (the hard cases for the Halal Cut pipeline).

Three passes over the source movie:
  1. AUDIO  - one ffmpeg astats pass -> per-second RMS profile. Windows are
     scored for speech-likeness (active but dynamic loudness) and
     music-likeness (sustained steady loudness stretches).
  2. SCAN   - YOLO person detection on coarse-sampled frames (fast model).
     Builds candidate windows; keeps the top ones by person presence/size.
  3. FINE   - on the best candidate windows: YOLO + deepface gender per
     sampled frame. Scores mixed-gender frames (a confident Woman AND a
     confident Man in the SAME frame), multi-person frames and motion.

Windows are then ranked (mixed-gender > speech > music > motion) and selected
with a minimum time-gap so the clips come from different parts of the movie.
Clips are re-encoded (h264/aac, exact duration) for fair pipeline timing.

Usage:
  python clip_selector.py --input movie.mkv --n 5 --window 20 --out output/bench
Outputs:
  output/bench/clips/clipNN_start_20s.mp4
  output/bench/clips_manifest.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from common import WORKSPACE, duration_of, ffmpeg, probe, run

# ---------------------------------------------------------------- audio pass

ASTATS_RX_FRAME = re.compile(r"pts_time:([0-9.]+)")
ASTATS_RX_RMS = re.compile(r"lavfi\.astats\.Overall\.RMS_level=(-?[0-9.]+|-inf)")


def audio_rms_profile(src: Path, cache: Path) -> np.ndarray:
    """Per-second Overall.RMS_level (dB) of the first audio stream.
    Cached to a .npy next to the output dir (one full-audio decode pass).

    ametadata=print:file=- writes key=value lines to STDOUT interleaved with
    the pts_time lines (stderr); bins are per audio frame (~21 ms), so we
    collect all bins and average them into 1-second buckets."""
    if cache.is_file():
        print(f"Reusing audio RMS profile {cache.name}")
        return np.load(cache)
    print("Pass 1/3: audio RMS profile (astats, ~1 full audio decode)...")
    t0 = time.time()
    p = subprocess.run(
        [str(ffmpeg()), "-hide_banner", "-v", "info", "-i", str(src),
         "-map", "0:a:0", "-vn", "-sn", "-dn",
         "-af", "astats=metadata=1:reset=1,ametadata=print:"
                "key=lavfi.astats.Overall.RMS_level:file=-",
         "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    times: list[float] = []
    rms: list[float] = []
    cur_t: float | None = None
    for line in (p.stdout or "").splitlines() + (p.stderr or "").splitlines():
        m = ASTATS_RX_FRAME.search(line)
        if m and "pts_time" in line:
            cur_t = float(m.group(1))
            continue
        m = ASTATS_RX_RMS.search(line)
        if m and cur_t is not None:
            v = m.group(1)
            db = -90.0 if v == "-inf" else float(v)
            times.append(cur_t)
            rms.append(db)
            cur_t = None
    if not rms:
        raise RuntimeError("astats produced no RMS data")
    # downsample the ~21ms bins into 1-second buckets (mean, ignoring -inf)
    n_sec = int(max(times)) + 1
    sums = np.zeros(n_sec)
    cnts = np.zeros(n_sec)
    idxs = np.minimum(np.asarray(times, dtype=np.int64), n_sec - 1)
    vals = np.asarray(rms, dtype=np.float64)
    ok = vals > -89.0
    np.add.at(sums, idxs[ok], vals[ok])
    np.add.at(cnts, idxs[ok], 1)
    prof = np.where(cnts > 0, sums / np.maximum(cnts, 1), -90.0)
    prof = prof.astype(np.float32)
    np.save(cache, prof)
    print(f"  {len(rms)} audio-frame bins -> {len(prof)} one-second bins "
          f"in {time.time() - t0:.0f}s")
    return prof


def audio_scores(prof: np.ndarray, start: int, wlen: int) -> tuple[float, float]:
    """(speech_score, music_score) for the window prof[start:start+wlen]."""
    seg = prof[start:start + wlen]
    if len(seg) < max(4, wlen // 2):
        return 0.0, 0.0
    active = (seg > -45.0) & (seg < -6.0)
    activity = float(active.mean())
    dyn = float(seg[active].std()) if active.sum() >= 3 else 0.0
    speech = activity * min(1.0, 0.3 + dyn / 10.0)
    # music: longest run of consecutive active bins with low local jitter
    best_run = run_here = 0
    vals: list[float] = []
    for i, a in enumerate(active):
        if a:
            run_here += 1
            vals.append(float(seg[i]))
        else:
            if run_here >= 4:
                sd = float(np.std(vals[-run_here:]))
                if sd < 4.0:
                    best_run = max(best_run, run_here)
            run_here = 0
    if run_here >= 4:
        sd = float(np.std(vals[-run_here:]))
        if sd < 4.0:
            best_run = max(best_run, run_here)
    music = min(1.0, best_run / max(6, wlen // 2))
    return speech, music


# ------------------------------------------------------------- vision passes

def open_video(src: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {src}")
    return cap


def grab(cap: cv2.VideoCapture, idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    return frame if ok else None


def coarse_scan(cap, fps: float, total: int, stride_s: float,
                detector) -> list[dict]:
    """Person presence/size on coarse-sampled frames (pass 2)."""
    stride = max(1, int(stride_s * fps))
    samples: list[dict] = []
    n = 0
    t0 = time.time()
    for idx in range(0, total, stride):
        frame = grab(cap, idx)
        if frame is None:
            continue
        dets = detector.detect(frame)
        H, W = frame.shape[:2]
        area = max((b[2] * b[3]) / (W * H) for b, _ in dets) if dets else 0.0
        samples.append({"idx": idx, "t": idx / fps, "n": len(dets),
                        "area": float(area)})
        n += 1
    print(f"  {n} frames scanned in {time.time() - t0:.0f}s "
          f"({sum(s['n'] > 0 for s in samples)} with people)")
    return samples


def window_person_score(samples: list[dict], t0: float, t1: float) -> float:
    in_win = [s for s in samples if t0 <= s["t"] < t1]
    if not in_win:
        return 0.0
    pres = sum(1 for s in in_win if s["n"] >= 1) / len(in_win)
    multi = sum(1 for s in in_win if s["n"] >= 2) / len(in_win)
    size = min(1.0, float(np.mean([s["area"] for s in in_win])) * 8)
    return 0.5 * pres + 0.3 * multi + 0.2 * size


def fine_window(cap, fps: float, start_idx: int, wlen: int, stride: int,
                detector, gender, diag: float) -> dict:
    """Deep gender pass on one window (pass 3): mixed-gender/multi/motion."""
    frames_stats = []
    prev_boxes: list[tuple[float, float]] = []
    idx = start_idx
    while idx < start_idx + wlen:
        frame = grab(cap, idx)
        if frame is not None:
            dets = detector.detect(frame)
            labels = []
            for box, _c in dets:
                crop = gender.person_crop(frame, box)
                label, conf = gender.classify(crop)
                if conf >= gender.threshold:
                    labels.append(label)
                else:
                    labels.append(None)
            centers = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for b, _ in dets]
            moved = False
            if prev_boxes and centers:
                for c in centers:
                    if min(((c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2) ** 0.5
                           for p in prev_boxes) > 0.02 * diag:
                        moved = True
                        break
            frames_stats.append({
                "idx": idx, "persons": len(dets),
                "woman": "Woman" in labels, "man": "Man" in labels,
                "labels": labels, "moved": moved,
            })
            prev_boxes = centers
        idx += stride
    nf = max(1, len(frames_stats))
    both = sum(1 for f in frames_stats if f["woman"] and f["man"])
    woman = sum(1 for f in frames_stats if f["woman"])
    multi = sum(1 for f in frames_stats if f["persons"] >= 2)
    motion = sum(1 for f in frames_stats if f["moved"])
    return {
        "frames": nf,
        "both_frac": both / nf,
        "woman_frac": woman / nf,
        "multi_frac": multi / nf,
        "motion_frac": motion / nf,
        "per_frame": frames_stats,
    }


# ------------------------------------------------------------------ selecting

def select(clips: list[dict], n: int, min_gap_s: float, dur: float) -> list[dict]:
    """Greedy diverse pick: best score first, >= min_gap_s apart."""
    picked: list[dict] = []
    for c in sorted(clips, key=lambda x: -x["score"]):
        if len(picked) >= n:
            break
        if all(abs(c["start"] - p["start"]) >= min_gap_s for p in picked):
            picked.append(c)
    if len(picked) < n:  # relax the gap, fill by score
        for c in sorted(clips, key=lambda x: -x["score"]):
            if len(picked) >= n:
                break
            if c not in picked:
                picked.append(c)
    return sorted(picked, key=lambda x: x["start"])[:n]


def extract_clip(src: Path, start_s: float, wlen_s: int, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        return dst
    run([str(ffmpeg()), "-y", "-v", "error",
         "-ss", f"{start_s:.3f}", "-t", f"{wlen_s}.0", "-i", str(src),
         "-map", "0:v:0", "-map", "0:a:0", "-sn", "-dn",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-ar", "48000", "-ac", "2",
         str(dst)])
    return dst


def thumbnail(cap, idx: int, dst: Path, width: int = 320) -> Path | None:
    frame = grab(cap, idx)
    if frame is None:
        return None
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (width, max(1, int(h * width / w))))
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return dst


# ----------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Select music+dialog, mixed-gender benchmark clips")
    ap.add_argument("--input", "-i", required=True)
    ap.add_argument("--out", default=str(WORKSPACE / "output" / "bench"))
    ap.add_argument("--n", type=int, default=5, help="number of clips")
    ap.add_argument("--window", type=float, default=20.0, help="clip seconds")
    ap.add_argument("--scan-stride", type=float, default=10.0,
                    help="coarse scan stride (s)")
    ap.add_argument("--fine-stride", type=float, default=2.0,
                    help="fine gender-pass stride (s)")
    ap.add_argument("--coarse-top", type=int, default=40,
                    help="candidate windows for the fine pass")
    ap.add_argument("--fine-top", type=int, default=24,
                    help="max windows for the (expensive) fine pass")
    ap.add_argument("--min-gap", type=float, default=600.0,
                    help="min seconds between picked clips")
    ap.add_argument("--min-score", type=float, default=0.30,
                    help="min total score for a clip to be picked")
    ap.add_argument("--start", type=float, default=60.0,
                    help="skip the first N seconds (credits)")
    ap.add_argument("--end-trim", type=float, default=120.0,
                    help="skip the last N seconds (credits)")
    args = ap.parse_args()

    src = Path(args.input).resolve()
    if not src.is_file():
        print(f"Input not found: {src}")
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips_dir = out / "clips"

    dur = duration_of(src)
    info = probe(src)
    fps = float(info["streams"][0].get("avg_frame_rate", "25/1").split("/")[0]) / \
        max(1, float(info["streams"][0].get("avg_frame_rate", "25/1").split("/")[1] or 1))
    cap = open_video(src)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    diag = (W * W + H * H) ** 0.5
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(dur * fps)
    wlen = int(round(args.window * fps))
    wlen_s = int(round(args.window))
    t_lo, t_hi = args.start, max(args.start + args.window, dur - args.end_trim)

    print(f"{src.name}: {dur / 60:.1f} min, {fps:.2f} fps, {W}x{H}")

    # pass 1 - audio
    prof = audio_rms_profile(src, out / "rms_profile.npy")

    # pass 2 - coarse person scan
    from video_blur import PersonDetector
    detector = PersonDetector(weights="yolo11n.pt", conf=0.35, imgsz=480)
    print("Pass 2/3: coarse person scan "
          f"(every {args.scan_stride:.0f}s)...")
    samples = coarse_scan(cap, fps, total, args.scan_stride, detector)

    # candidate windows (stride = window/2, overlapping)
    wstep = max(1, int(args.window / 2))
    cands: list[dict] = []
    tt = t_lo
    while tt + args.window <= t_hi:
        s0 = int(tt)
        speech, music = audio_scores(prof, s0, wlen_s)
        person = window_person_score(samples, tt, tt + args.window)
        if speech > 0.05 or person > 0.1:      # cheap prefilter
            cands.append({"start": s0, "speech": speech, "music": music,
                          "person": person})
        tt += wstep
    cands.sort(key=lambda c: -(0.4 * c["person"] + 0.35 * c["speech"] +
                               0.25 * c["music"]))
    cands = cands[:args.coarse_top]
    # drop near-duplicate overlaps, keep the best of each cluster
    dedup: list[dict] = []
    for c in cands:
        if all(abs(c["start"] - d["start"]) >= args.window for d in dedup):
            dedup.append(c)
    cands = dedup[:args.fine_top]
    print(f"Fine pass on {len(cands)} candidate windows...")

    # pass 3 - fine gender scoring
    from video_blur import GenderClassifier
    gender = GenderClassifier(threshold=0.80)
    scored: list[dict] = []
    for i, c in enumerate(cands):
        fine = fine_window(cap, fps, int(c["start"] * fps), wlen,
                           max(1, int(args.fine_stride * fps)),
                           detector, gender, diag)
        speech, music = audio_scores(prof, c["start"], wlen_s)
        score = (0.45 * fine["both_frac"] + 0.20 * speech + 0.15 * music +
                 0.10 * fine["motion_frac"] + 0.10 * fine["multi_frac"])
        rec = {**c, "speech": speech, "music": music, **fine, "score": score}
        scored.append(rec)
        print(f"  [{i + 1}/{len(cands)}] t={c['start'] // 60:.0f}:{c['start'] % 60:02d}"
              f" both={fine['both_frac']:.2f} woman={fine['woman_frac']:.2f}"
              f" multi={fine['multi_frac']:.2f} motion={fine['motion_frac']:.2f}"
              f" speech={speech:.2f} music={music:.2f} -> {score:.3f}")

    good = [c for c in scored if c["both_frac"] >= 0.20 and c["score"] >= args.min_score]
    pool = good if len(good) >= args.n else scored  # relax if needed
    picked = select(pool, args.n, args.min_gap, dur)
    if len(picked) < args.n:
        print(f"WARNING: only {len(picked)} clips selected "
              f"(wanted {args.n}) - movie may lack mixed-gender windows")

    # extract + manifest
    manifest = {"source": str(src), "duration_s": dur, "fps": fps,
                "window_s": wlen_s, "clips": []}
    for k, c in enumerate(picked, 1):
        name = f"clip{k:02d}_t{c['start'] // 60:02d}{c['start'] % 60:02d}_{wlen_s}s.mp4"
        dst = clips_dir / name
        extract_clip(src, float(c["start"]), wlen_s, dst)
        thumb = thumbnail(cap, int(c["start"] * fps) + wlen // 2,
                          clips_dir / f"{dst.stem}.jpg")
        manifest["clips"].append({
            "file": str(dst), "name": name, "start_s": c["start"],
            "start_ts": f"{c['start'] // 3600}:{c['start'] % 3600 // 60:02d}:{c['start'] % 60:02d}",
            "duration_s": wlen_s, "score": round(c["score"], 3),
            "scores": {"both_frac": round(c["both_frac"], 3),
                       "woman_frac": round(c["woman_frac"], 3),
                       "multi_frac": round(c["multi_frac"], 3),
                       "motion_frac": round(c["motion_frac"], 3),
                       "speech": round(c["speech"], 3),
                       "music": round(c["music"], 3)},
            "thumbnail": str(thumb) if thumb else None,
        })
        print(f"  extracted {name} (score {c['score']:.3f})")
    cap.release()

    man = out / "clips_manifest.json"
    with open(man, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest: {man} ({len(manifest['clips'])} clips)")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
