"""Scene boundary authority for Halal Cut.

Why this exists (user feedback round 3: "blur starts in the scene BEFORE the
one with women"): the in-loop 64x64 thumb diff (pdiff > 22) fired on every
dance-motion spike (869 "cuts" in 180 s of wedding footage = noise), which
kept resetting tracks mid-shot, while real soft cuts/dissolves were missed —
so segment pads and hold windows crossed actual scene boundaries.

Fix: one offline ffmpeg pass computes proper scene-change scores for the
whole file (single sequential decode, faster than realtime on CPU). The
`select=gt(scene,T)` score fires on hard cuts (score ~1.0) AND soft
dissolves (score 0.4-0.7), unlike the thumb diff which only sees hard
pixel deltas. The resulting boundary list is THE authority every stage
clamps to:

  * sparse detect: scene_start + end-pad never cross a boundary
  * front recall / focus mode: segments clamped at creation
  * blur pass: hold + ramp intervals intersected with the owning scene

A conservative thumb hard-cut fallback (pdiff > 28, consecutive spikes
only) still runs live during detect and can append boundaries.

API:
  scene_bounds(src, fps, total) -> sorted list[int] of first-frame indices
      (0 is implied and always present)
  scene_of(frame, bounds)      -> (scene_start, scene_end_exclusive)
  clamp_span(start, end, ...)  -> (start, end) inside one scene
  clamp_segments(segs, bounds) -> endpoints rewritten in place
"""
from __future__ import annotations

import bisect
import subprocess
from pathlib import Path

import numpy as np

from common import ffmpeg

SCENE_SCORE_THRESH = 0.42  # select='scene' score for soft cuts/dissolves


def scene_bounds_from_ffmpeg(src: Path, fps: float, total: int,
                             threshold: float = SCENE_SCORE_THRESH
                             ) -> list[int]:
    """Scene boundaries for `src` as first-frame indices of each new shot."""
    cmd = [
        str(ffmpeg()), "-hide_banner", "-nostats",
        "-i", str(src),
        # scene scores on a 640-wide copy: identical cut list on the test
        # footage, less work per frame (big win on 4K sources)
        "-vf", ("scale=640:-2,select='gt(scene,%s)',metadata=print:file=-"
                % f"{threshold:.2f}"),
        "-an", "-sn", "-dn", "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    events: list[float] = []
    for line in (proc.stdout or "").splitlines() + (proc.stderr or "").splitlines():
        line = line.strip()
        if not line.startswith("frame:"):
            continue
        pts = None
        for part in line.split():
            if part.startswith("pts_time:"):
                try:
                    pts = float(part.split(":", 1)[1])
                except ValueError:
                    pts = None
        if pts is None:
            continue
        frame = int(round(pts * fps))
        if 1 <= frame < (total - 1 if total else 10 ** 9):
            events.append(frame)
    bounds = sorted(set(events))
    if not bounds or bounds[0] != 0:
        bounds = [0] + [b for b in bounds if b > 0]
    return bounds


def scene_bounds(src: Path, fps: float, total: int,
                 threshold: float = SCENE_SCORE_THRESH) -> list[int]:
    """Public entry; tolerant to ffmpeg failures (returns [0])."""
    try:
        b = scene_bounds_from_ffmpeg(src, fps, total, threshold)
        if len(b) <= 1:
            print(f"scene_cuts: ffmpeg found no cuts (threshold {threshold})")
        else:
            gaps = np.diff(b)
            print(f"scene_cuts: {len(b)} boundaries "
                  f"(median gap {float(np.median(gaps)) / fps:.2f}s, "
                  f"min {int(gaps.min())}f, max {int(gaps.max())}f)")
        return b
    except Exception as e:
        print(f"scene_cuts: ffmpeg scene pass failed ({type(e).__name__}: {e}) "
              f"-> falling back to live thumb cuts only")
        return [0]


def scene_of(frame: int, bounds: list[int]) -> tuple[int, int]:
    """(scene_start, scene_end_exclusive) for `frame`. bounds sorted ints."""
    if not bounds:
        return (0, 10 ** 9)
    i = bisect.bisect_right(bounds, frame) - 1
    i = max(0, i)
    start = bounds[i]
    end = bounds[i + 1] if i + 1 < len(bounds) else 10 ** 9
    return (start, end)


def clamp_span(start: int, end: int, bounds: list[int],
               last_frame: int | None = None) -> tuple[int, int]:
    """Clamp [start, end] (inclusive) into the single scene containing start."""
    s0, s1 = scene_of(max(0, int(start)), bounds)
    lo = max(int(start), s0)
    hi = min(int(end), s1 - 1)
    if last_frame is not None:
        hi = min(hi, int(last_frame))
    if hi < lo:
        hi = lo
    return (lo, hi)


def clamp_segments(segments: list, bounds: list[int],
                   last_frame: int | None = None) -> list:
    """Clamp every Segment's [start, end] to its owning scene (in place).

    Segment is a mutable dataclass, so endpoint fields are rewritten and
    the same list is returned for convenience.
    """
    for s in segments:
        lo, hi = clamp_span(s.start, s.end, bounds, last_frame)
        if lo != s.start or hi != s.end:
            s.start, s.end = int(lo), int(hi)
    return segments
