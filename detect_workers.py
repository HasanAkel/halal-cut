"""Parallel sparse detection: CPU and Intel iGPU (or several devices) at once.

The film is cut into chunks at SCENE BOUNDARIES (tracking resets at every
cut anyway, so chunked detection makes the same decisions as one long
pass). N worker processes each load the models once on their own device
(env HALAL_ACCEL per worker: gpu / cpu / auto / off) and pull chunks from a
shared queue (atomic claim files), so a faster device simply processes more
chunks. Each finished chunk is saved to disk; the main process merges them
into one segment list + one audit JSON.

Used by video_blur.py --detect-workers gpu,cpu  (halal_cut.py --workers).

Worker entry point (spawned by run_parallel_detect):
    python detect_workers.py --job <jobdir> --worker <k>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

UID_STRIDE = 20_000          # track ids per chunk (chunk k: k*UID_STRIDE..)
MAX_CHUNKS = 400             # keeps ids < 8M (< RECALL_UID_BASE 10M)
MIN_CHUNK_SEC = 20.0
SEEK_GAP = 1500              # frames: walk with grab() below, seek above

ARG_KEYS = ("style", "conf", "imgsz", "yolo_weights", "gender_threshold",
            "gender_mode", "max_seconds", "anime_body_width_scale",
            "anime_body_height_scale", "detect_every")


def plan_chunks(bounds: list[int], n_frames: int, fps: float,
                min_sec: float = MIN_CHUNK_SEC) -> list[tuple[int, int]]:
    """Scene-aligned [start, end) chunks of >= min_sec (fewer than
    MAX_CHUNKS; long films get longer chunks)."""
    min_len = max(int(min_sec * fps), n_frames // MAX_CHUNKS + 1)
    cuts = sorted({b for b in bounds if 0 < b < n_frames})
    chunks, start = [], 0
    for c in cuts:
        if c - start >= min_len:
            chunks.append((start, c))
            start = c
    if start < n_frames:
        if chunks and n_frames - start < min_len // 2:
            chunks[-1] = (chunks[-1][0], n_frames)     # tiny tail: merge
        else:
            chunks.append((start, n_frames))
    return chunks


def _seg_json(s) -> dict:
    return {"uid": s.uid, "start": s.start, "end": s.end, "box0": list(s.box0),
            "box1": list(s.box1), "conf": s.conf, "scene": s.scene}


def _seg_obj(d: dict):
    from video_blur import Segment
    return Segment(int(d["uid"]), int(d["start"]), int(d["end"]),
                   tuple(d["box0"]), tuple(d["box1"]), float(d["conf"]),
                   scene=int(d.get("scene", -1)))


# ----------------------------------------------------------------- worker

def worker_main(jobdir: Path, wid: int) -> int:
    import cv2

    import sparse_detect
    from common import utf8_console
    utf8_console()
    job = json.loads((jobdir / "job.json").read_text(encoding="utf-8"))
    args = SimpleNamespace(**job["args"])
    sparse_detect.set_scene_bounds(job["bounds"])
    fps, total = float(job["fps"]), int(job["total"])
    cap = cv2.VideoCapture(job["src"])
    if not cap.isOpened():
        print(f"worker {wid}: cannot open {job['src']}")
        return 2
    models = sparse_detect.make_models(args)
    import ov_accel
    print(f"worker {wid}: {ov_accel.describe()}", flush=True)
    pos = 0
    done = 0
    for i, (a, b) in enumerate(job["chunks"]):
        try:
            fd = os.open(str(jobdir / f"claim_{i}"), os.O_CREAT | os.O_EXCL)
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        if a - pos > SEEK_GAP:
            cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        else:
            for _ in range(a - pos):
                if not cap.grab():
                    break
        pos = a
        segs = sparse_detect.detect_pass_sparse(
            cap, total, fps, args, jobdir / f"chunk_{i}.audit.json",
            start_frame=a, end_frame=b, uid_base=i * UID_STRIDE, models=models)
        pos = b + 1          # the loop reads one frame past the chunk end
        doc = {"chunk": i, "range": [a, b], "worker": wid,
               "device": ov_accel.describe(), "sec": round(time.time() - t0, 2),
               "segments": [_seg_json(s) for s in segs],
               "candidates": [_seg_json(s) for s in
                              sparse_detect.get_behind_candidates()],
               "audit": sparse_detect._LAST_DOC}
        tmp = jobdir / f"chunk_{i}.part"
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        os.replace(tmp, jobdir / f"chunk_{i}.json")
        done += 1
        print(f"worker {wid}: chunk {i} [{a}:{b}] {b - a} frames in "
              f"{time.time() - t0:.1f}s", flush=True)
    cap.release()
    print(f"worker {wid}: finished {done} chunk(s)", flush=True)
    return 0


# ----------------------------------------------------------------- parent

def run_parallel_detect(src: Path, args, audit_out: Path, bounds: list[int],
                        fps: float, total: int, devices: list[str]):
    """Run detection with one worker per entry of `devices` (gpu/cpu/auto/
    off), merge, write `audit_out`, return (segments, candidates)."""
    import sparse_detect

    limit = int((args.max_seconds or 10 ** 9) * fps)
    n_frames = min(total, limit) if total else limit
    chunks = plan_chunks(bounds, n_frames, fps)
    jobdir = audit_out.with_suffix(".jobs")
    if jobdir.exists():
        shutil.rmtree(jobdir, ignore_errors=True)
    jobdir.mkdir(parents=True)
    job = {"src": str(Path(src).resolve()), "fps": fps, "total": n_frames,
           "bounds": bounds, "chunks": chunks,
           "args": {k: getattr(args, k, None) for k in ARG_KEYS}}
    (jobdir / "job.json").write_text(json.dumps(job), encoding="utf-8")
    print(f"Parallel detect: {len(chunks)} scene-aligned chunks, "
          f"workers = {', '.join(devices)}")

    procs = []
    for k, dev in enumerate(devices):
        env = dict(os.environ, HALAL_ACCEL=dev, HALAL_QUIET_BARS="1",
                   PYTHONIOENCODING="utf-8")
        log = open(jobdir / f"worker_{k}.log", "w", encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()),
             "--job", str(jobdir), "--worker", str(k)],
            stdout=log, stderr=subprocess.STDOUT, env=env,
            cwd=str(Path(__file__).resolve().parent))
        procs.append((p, log, dev))
    t0 = time.time()
    last = -1
    while any(p.poll() is None for p, _l, _d in procs):
        n_done = len(list(jobdir.glob("chunk_*.json")))
        if n_done != last:
            el = time.time() - t0
            print(f"  detect chunks {n_done}/{len(chunks)} ({el:.0f}s)", flush=True)
            last = n_done
        time.sleep(2.0)
    for p, log, dev in procs:
        log.close()
        if p.returncode != 0:
            print(f"  worker ({dev}) exited {p.returncode}; see "
                  f"{jobdir / 'worker_*.log'}")

    # merge (missing chunks -> run here so the result is always complete)
    segments, cands, tracks, per_dev = [], [], [], {}
    stats = {"detect_calls": 0, "empty_skip_cycles": 0, "frames": 0}
    calls = errors = 0
    base_doc = None
    for i, (a, b) in enumerate(chunks):
        f = jobdir / f"chunk_{i}.json"
        if not f.is_file():
            print(f"  chunk {i} missing -> processing in the main process")
            import cv2
            sparse_detect.set_scene_bounds(bounds)
            cap = cv2.VideoCapture(str(src))
            cap.set(cv2.CAP_PROP_POS_FRAMES, a)
            segs = sparse_detect.detect_pass_sparse(
                cap, n_frames, fps, args, jobdir / f"chunk_{i}.audit.json",
                start_frame=a, end_frame=b, uid_base=i * UID_STRIDE)
            cap.release()
            doc = {"segments": [_seg_json(s) for s in segs],
                   "candidates": [_seg_json(s) for s in
                                  sparse_detect.get_behind_candidates()],
                   "audit": sparse_detect._LAST_DOC, "device": "main", "sec": 0}
        else:
            doc = json.loads(f.read_text(encoding="utf-8"))
        segments += [_seg_obj(d) for d in doc["segments"]]
        cands += [_seg_obj(d) for d in doc["candidates"]]
        au = doc.get("audit") or {}
        base_doc = base_doc or au
        tracks += au.get("tracks", [])
        for k in stats:
            stats[k] += int((au.get("sparse_stats") or {}).get(k, 0))
        calls += int(au.get("classifier_calls", 0))
        errors += int(au.get("classifier_errors", 0))
        d = per_dev.setdefault(doc.get("device", "?"), {"chunks": 0, "frames": 0,
                                                       "sec": 0.0})
        d["chunks"] += 1
        d["frames"] += b - a
        d["sec"] += float(doc.get("sec", 0))
    segments.sort(key=lambda s: s.start)
    cands.sort(key=lambda s: s.start)
    out = dict(base_doc or {})
    out.update({"tracks": tracks, "sparse_stats": stats,
                "classifier_calls": calls, "classifier_errors": errors,
                "parallel_detect": {"chunks": len(chunks), "workers": devices,
                                    "wall_sec": round(time.time() - t0, 1),
                                    "per_device": per_dev}})
    audit_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sparse_detect._LAST_BEHIND_CANDIDATES = list(cands)
    for dev, d in per_dev.items():
        print(f"  {dev}: {d['chunks']} chunks, {d['frames']} frames, "
              f"busy {d['sec']:.0f}s")
    print(f"Parallel detect done in {time.time() - t0:.0f}s: "
          f"{len(segments)} segments, {len(tracks)} tracks")
    shutil.rmtree(jobdir, ignore_errors=True) if not os.environ.get(
        "HALAL_KEEP_JOBS") else None
    return segments, cands


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--worker", type=int, required=True)
    a = ap.parse_args()
    sys.exit(worker_main(Path(a.job), a.worker))
