"""Scene-sparse detection schedule for Halal Cut.

See OPTIMIZATIONS.md for drawbacks. Priority: never blur men; missing a
low-fitna / brief woman is acceptable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from video_blur import (
    ANIME_MAN_VETO_CONF,
    ANIME_MIN_FITNA,
    ANIME_REQUIRE_FITNA,
    ANIME_WD14_GIRL_MARGIN,
    ANIME_WD14_MIN_GIRL,
    ANIME_WD14_MIN_SIDE,
    Box,
    Segment,
    TrackAudit,
    center,
    extract_face_or_person,
    pad_box,
)
from scene_cuts import scene_of


SCENE_CUT_PDIFF = 22.0          # 64x64 gray MAD; hard cut
EMPTY_SKIP_SEC = 1.0            # no woman → next detect in 1s (was 2s; misses FG)
SCENE_BURST_SEC = 1.5           # after a cut: dense sampling while empty ...
SCENE_BURST_STEP_SEC = 0.25     # ... every 0.25 s (bride at 2:05 fix)
ACTIVE_RESAMPLE_SEC = float(os.environ.get(
    "HALAL_ACTIVE_RESAMPLE_SEC", "0.5"))   # woman present → re-check box ~2x/sec
MOTION_REDETECT_MAD = 18.0      # ROI patch change → force redetect
THUMB_EVERY = 2                 # scene thumbs every N frames (cheap)
HOLD_AFTER_LOCK_SEC = float(os.environ.get(
    "HALAL_LOCK_RECHECK_SEC", "1.0"))   # after lock: recheck window
# (was 2.5s; user round 3: dance women with clear faces were missed between
# 2.5s samples — 1s cadence catches spinning dancers; costs ~2x gender
# calls only in scenes with locked tracks)
FIND_WINDOW_SEC = 0.75          # while hunting: dense re-check (recall first)

# Live: blur foreground women; skip tiny background people.
LIVE_FG_AREA_FRAC = float(os.environ.get(
    "HALAL_FG_AREA_FRAC", "0.015"))         # box area / frame >= 1.5% → foreground
LIVE_FG_MAX_CLASSIFY = 10       # cap gender calls per sample (largest+central)
LIVE_FG_NEW_WHEN_ACTIVE = 5     # once blurring, still hunt more FG women
LIVE_FG_WOMAN_THR = 0.80        # Woman P to blur a foreground person
LIVE_BG_SKIP = True             # background (small) people: no blur attempt
LIVE_LOCKED_NEED = 1            # FG Woman hits required to lock blur
LIVE_HOLD_MISSES = int(os.environ.get(
    "HALAL_HOLD_MISSES", "16"))  # keep locked box this many unmatched samples
LIVE_SEGMENT_PAD_SEC = float(os.environ.get(
    "HALAL_SEGMENT_PAD_SEC", "0.50"))  # blur extends ±pad around a Woman hit
# (0.30 in round 3 first pass; restored 0.50 — with hold 1.0s this fuses
# neighbouring dance pieces into steady cover; both are scene-clamped)
# Pad is clamped to the current scene (never across a scene boundary).
LIVE_MATCH_SCALE = 0.55         # tighter track match (avoid bride↔neighbor merge)
# Locked tracks are re-matched by box position only. Position matching can
# hand a woman's lock to a man who steps into her spot (crossing dancers,
# re-acquire after a hold gap), so the gender is re-checked on a re-match
# after any miss and on every Nth plain refresh; a confident Man ends the
# lock immediately.
LOCK_RECHECK_EVERY = max(1, int(os.environ.get(
    "HALAL_LOCK_RECHECK_EVERY", "3")))
LOCK_MAN_VETO = 0.85

# FG persons whose gender never confirmed (no face) are recorded as candidate
# segments for the behind/appearance recall pass (behind_recall.py).
_LAST_BEHIND_CANDIDATES: list[Segment] = []


def get_behind_candidates() -> list[Segment]:
    """Candidates recorded by the most recent detect_pass_sparse() call."""
    return list(_LAST_BEHIND_CANDIDATES)


def set_scene_bounds(bounds: list[int]) -> None:
    """Install the offline scene-boundary authority (scene_cuts.py)."""
    global _SCENE_BOUNDS
    _SCENE_BOUNDS = list(bounds)


_SCENE_BOUNDS: list[int] = [0]
_LAST_DOC: dict = {}   # audit doc of the most recent detect_pass_sparse()


@dataclass
class ActiveBlur:
    uid: int
    box: Box
    last_patch: np.ndarray | None = None
    confirms: int = 1  # live: FG Woman hits before locking blur
    misses: int = 0    # consecutive unmatched detects while locked
    refreshes: int = 0  # locked re-matches since lock (drives gender recheck)


def _thumb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2GRAY)


def _pdiff(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 999.0
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def _roi_patch(frame: np.ndarray, box: Box, size: int = 32) -> np.ndarray:
    H, W = frame.shape[:2]
    x, y, w, h = box
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(W, int(x + w))
    y1 = min(H, int(y + h))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((size, size), np.uint8)
    crop = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def _expand_anime_box(box: Box, W: int, H: int, args) -> Box:
    from anime_models import AnimeGenderClassifier
    return AnimeGenderClassifier.face_to_character_box(
        box, W, H,
        width_scale=args.anime_body_width_scale,
        height_scale=args.anime_body_height_scale)


def _gate_crop(frame: np.ndarray, box: Box, W: int, H: int, args, style: str):
    if style != "anime":
        x, y, w, h = box
        return frame[max(0, int(y)):min(H, int(y + h)),
                     max(0, int(x)):min(W, int(x + w))]
    bb = _expand_anime_box(box, W, H, args)
    bx, by, bw, bh = (int(v) for v in bb)
    return frame[max(0, by):min(H, by + bh), max(0, bx):min(W, bx + bw)]


def classify_blur_worthy(
    frame: np.ndarray,
    box: Box,
    conf: float,
    classifier,
    style: str,
    args,
    W: int,
    H: int,
    audit: TrackAudit,
    frame_idx: int,
) -> tuple[bool, Box, str]:
    """Return (blur_ok, blur_box, note). Fail-open for men."""
    vote_crop = extract_face_or_person(classifier, frame, box, style)
    label, gconf = classifier.classify(vote_crop)
    gate = _gate_crop(frame, box, W, H, args, style)
    audit.add_vote(label, gconf, frame_idx, vote_crop, gate if label == "Woman" else None)

    if label == "Man" and gconf >= (ANIME_MAN_VETO_CONF if style == "anime" else 0.85):
        return False, box, f"man veto P={gconf:.2f}"

    if style == "anime":
        from anime_models import confirm_woman_wd14
        # Sparse: one strong WD14+fitna sample is enough (false neg OK).
        # Still require woman-leaning OR run WD14 only when not hard-Man.
        if label == "Man":
            return False, box, "man label"
        ok, pg, pb, note = confirm_woman_wd14(
            gate if gate.size else vote_crop,
            min_girl=ANIME_WD14_MIN_GIRL,
            margin=ANIME_WD14_GIRL_MARGIN,
            min_side=max(48, ANIME_WD14_MIN_SIDE // 2),  # body crops are larger
            require_fitna=ANIME_REQUIRE_FITNA,
            min_fitna=ANIME_MIN_FITNA,
        )
        audit.wd14_note = note
        if not ok:
            return False, box, note
        blur_box = _expand_anime_box(box, W, H, args)
        audit.decision = f"blur (sparse anime: {note})"
        return True, blur_box, note

    # live-action: foreground women. Background (tiny) boxes are skipped
    # upstream. One strong Woman hit is enough — RetinaFace face-align is
    # the gate; Man veto above already fired on face-aligned Man.
    frame_area = float(W * H) or 1.0
    x, y, w, h = box
    area_frac = (w * h) / frame_area
    thr = max(float(args.gender_threshold), LIVE_FG_WOMAN_THR)
    if label == "Woman" and gconf >= thr and area_frac >= LIVE_FG_AREA_FRAC:
        return True, box, f"FG Woman P={gconf:.2f} area={area_frac:.3f}"
    return False, box, f"skip live {label} P={gconf:.2f} area={area_frac:.3f}"


def match_active(prev: list[ActiveBlur], boxes: list[Box]) -> list[int]:
    """Map each new box to previous active index or -1."""
    mapping = [-1] * len(boxes)
    used = set()
    pairs = []
    for i, a in enumerate(prev):
        pc = center(a.box)
        for j, b in enumerate(boxes):
            cc = center(b)
            d = ((pc[0] - cc[0]) ** 2 + (pc[1] - cc[1]) ** 2) ** 0.5
            scale = (a.box[2] + a.box[3] + b[2] + b[3]) / 4.0
            if d <= max(40.0, scale * LIVE_MATCH_SCALE):
                pairs.append((d, i, j))
    pairs.sort()
    for _, i, j in pairs:
        if i in used or mapping[j] >= 0:
            continue
        used.add(i)
        mapping[j] = i
    return mapping


def _fg_rank(box: Box, W: int, H: int) -> float:
    """Prefer large + central people (bride-like) over tall edge extras."""
    x, y, w, h = box
    area = w * h
    cx = (x + w * 0.5) / max(W, 1)
    cy = (y + h * 0.5) / max(H, 1)
    dist = ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5
    return area * (1.0 + 0.75 * (1.0 - min(1.0, dist / 0.7)))


def _record_candidate(
    cands: list["Segment"],
    uid: int,
    idx: int,
    box: Box,
    conf: float,
    votes: dict,
    W: int,
    H: int,
    fps: float,
    audit: "TrackAudit | None" = None,
) -> None:
    """Record an FG person whose gender was NOT confirmed as Woman (and not
    a hard Man veto) for the behind/appearance recall pass. These are the
    no-face back-of-head shots that fail YuNet. Pieces of the same uid
    within ~1s are merged into one span."""
    if audit is not None and audit.confs_man:
        if max(audit.confs_man) >= 0.85:
            return   # hard man veto — never a candidate
    frame_area = float(W * H) or 1.0
    if (box[2] * box[3]) / frame_area < LIVE_FG_AREA_FRAC:
        return   # background people are not candidates
    if cands and cands[-1].uid == uid and idx - cands[-1].end <= fps:
        last = cands[-1]
        cands[-1] = Segment(last.uid, last.start, idx, last.box0, box, conf)
        return
    cands.append(Segment(uid, idx, idx, box, box, conf))


def make_models(args) -> tuple:
    """(detector, gender classifier) for args.style (loaded once per process)."""
    if args.style == "anime":
        from anime_models import AnimeFaceDetector, AnimeGenderClassifier
        return (AnimeFaceDetector(conf=args.conf, imgsz=args.imgsz),
                AnimeGenderClassifier(threshold=args.gender_threshold))
    from video_blur import GenderClassifier, PersonDetector
    return (PersonDetector(args.yolo_weights, args.conf, args.imgsz),
            GenderClassifier(args.gender_threshold))


def detect_pass_sparse(cap, total: int, fps: float, args, audit_out: Path,
                       *, start_frame: int = 0, end_frame: int | None = None,
                       uid_base: int = 0, models: tuple | None = None
                       ) -> list[Segment]:
    """Sparse detection over frames [start_frame, end_frame).

    Chunked use (parallel detect workers): `cap` must already be positioned
    at start_frame and chunks must start/end on scene boundaries; tracking
    resets at every scene cut anyway, so a chunked run makes the same
    decisions as one sequential pass. `uid_base` keeps track ids unique
    across chunks; `models` = (detector, classifier) reuses loaded models.
    """
    global _LAST_DOC
    style = args.style
    detector, classifier = models if models is not None else make_models(args)

    print("=" * 70)
    print("SPARSE DETECT: scene-cut + empty skip + box reuse")
    print("  Priority: NEVER blur men; missing brief/low-fitna women OK")
    print(f"  empty_skip={EMPTY_SKIP_SEC}s  active_resample={ACTIVE_RESAMPLE_SEC}s"
          + (f"  live_pad={LIVE_SEGMENT_PAD_SEC}s" if style == "live" else ""))
    print("  See OPTIMIZATIONS.md for drawbacks")
    print("=" * 70)

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    limit = int((args.max_seconds or 10 ** 9) * fps)
    if end_frame is not None:
        limit = min(limit, int(end_frame))
    empty_skip = max(1, int(EMPTY_SKIP_SEC * fps))
    scene_burst_len = int(SCENE_BURST_SEC * fps)
    scene_burst_step = max(1, int(SCENE_BURST_STEP_SEC * fps))
    burst_until = int(start_frame) + scene_burst_len
    active_every = max(1, int(ACTIVE_RESAMPLE_SEC * fps))
    after_lock_every = max(1, int(HOLD_AFTER_LOCK_SEC * fps))
    seg_pad = max(0, int(LIVE_SEGMENT_PAD_SEC * fps)) if style == "live" else 0
    frame_limit = min(total, limit) if total else limit

    next_detect = int(start_frame)
    prev_thumb = None
    active: list[ActiveBlur] = []
    audits: dict[int, TrackAudit] = {}
    segments: list[Segment] = []
    next_uid = int(uid_base)
    n_detects = 0
    n_skips = 0
    # FG persons whose gender was never confirmed (no face / uncertain):
    # kept as candidate segments for the behind/appearance recall pass.
    bg_candidates: list[Segment] = []
    # First frame of the current scene; pad must never cross this boundary.
    scene_start = 0

    # open segment bookkeeping: uid -> (start, box0)
    open_seg: dict[int, tuple[int, Box]] = {}

    def close_uid(uid: int, end: int, box1: Box, *, end_pad: bool = True):
        if uid not in open_seg:
            return
        start, box0 = open_seg.pop(uid)
        # Live: pad end so a hit covers nearby frames (e.g. 100 when hit at 103).
        # Never pad past the owning scene boundary (scene_cuts authority) —
        # blur must never bleed into the next shot.
        if seg_pad and end_pad:
            _s0, s1 = scene_of(end, _SCENE_BOUNDS)
            end_p = min(frame_limit - 1, end + seg_pad, s1 - 1)
        else:
            end_p = end
        if end_p >= start:
            segments.append(Segment(uid, start, end_p, box0, box1, 1.0))

    def open_or_extend(uid: int, idx: int, blur_box: Box, conf: float = 1.0):
        """Open a live segment with backward pad, or extend an open one.

        Backward pad is clamped to scene_start (scene_cuts authority) so
        blur never bleeds into the previous shot.
        """
        if uid not in open_seg:
            if seg_pad:
                s0, _s1 = scene_of(idx, _SCENE_BOUNDS)
                start = max(s0, idx - seg_pad)
            else:
                start = idx
            open_seg[uid] = (start, blur_box)
            return
        start, box0 = open_seg[uid]
        if idx > start:
            segments.append(Segment(uid, start, idx, box0, blur_box, conf))
        open_seg[uid] = (idx, blur_box)

    def close_all(end: int, *, end_pad: bool = True):
        for uid in list(open_seg.keys()):
            box = next((a.box for a in active if a.uid == uid), open_seg[uid][1])
            close_uid(uid, end, box, end_pad=end_pad)

    pbar = tqdm(total=(min(total, limit) if total else limit) - int(start_frame),
                unit="f", desc="sparse", disable=bool(os.environ.get("HALAL_QUIET_BARS")))
    idx = int(start_frame)
    while True:
        ok, frame = cap.read()
        if not ok or idx >= limit:
            break

        do_thumb = (idx % THUMB_EVERY == 0)
        thumb = _thumb(frame) if do_thumb else prev_thumb
        # Cut sources: (a) the offline scene-boundary authority (hard cuts +
        # soft dissolves via ffmpeg scene scores) and (b) a CONSERVATIVE live
        # thumb fallback. The old pdiff>22 fired on every dance-motion spike
        # (869 false cuts in 180s), resetting tracks mid-shot; 28 + the
        # offline bounds keep resets at real cuts only.
        # live thumb fallback ONLY when the offline ffmpeg scene pass gave
        # nothing: on real footage it fired on fast pans / close-ups and
        # split one woman into a new track every 2 frames (Godfather 98.5 s)
        hard_cut = (do_thumb and len(_SCENE_BOUNDS) <= 1
                    and _pdiff(prev_thumb, thumb) > 28.0)
        _s0, _s1 = scene_of(idx, _SCENE_BOUNDS)
        # Offline boundaries are checked on EVERY frame: gating them on
        # do_thumb silently dropped every cut that fell on an odd frame, so
        # locked tracks leaked into the next shot and latched onto whoever
        # stood nearest (men included).
        auth_cut = (_s0 == idx and idx > 0)
        cut = hard_cut or auth_cut

        force = False
        if cut:
            # Close hard at cut-1; do not forward-pad into the new scene.
            close_all(idx - 1, end_pad=False)
            # Truncate any already-emitted segments whose end-pad crossed the cut.
            for i, s in enumerate(segments):
                if s.end >= idx:
                    segments[i] = Segment(
                        s.uid, s.start, idx - 1, s.box0, s.box1, s.conf)
            segments[:] = [s for s in segments if s.end >= s.start]
            active = []
            scene_start = idx
            burst_until = idx + scene_burst_len
            next_detect = idx
            force = True

        # motion on active ROIs → redetect
        if active and idx >= next_detect - 1:
            for a in active:
                if a.last_patch is None:
                    continue
                patch = _roi_patch(frame, a.box)
                if _pdiff(a.last_patch, patch) > MOTION_REDETECT_MAD:
                    force = True
                    next_detect = idx
                    break

        if idx >= next_detect or force:
            n_detects += 1
            dets_all = detector.detect(frame)
            frame_area = float(W * H) or 1.0
            # Match locked women against ALL person boxes (not FG-filtered),
            # otherwise a briefly-smaller YOLO box drops the track.
            all_boxes = [b for b, _ in dets_all]
            mapping_all = (match_active(active, all_boxes)
                           if active and all_boxes else [-1] * len(all_boxes))

            # New gender calls: foreground only (large+central first, capped).
            if style == "live":
                dets = [
                    (b, c) for b, c in dets_all
                    if (b[2] * b[3]) / frame_area >= LIVE_FG_AREA_FRAC
                ]
                dets = sorted(
                    dets, key=lambda d: _fg_rank(d[0], W, H), reverse=True)
                if len(dets) > LIVE_FG_MAX_CLASSIFY:
                    dets = dets[:LIVE_FG_MAX_CLASSIFY]
            else:
                dets = dets_all

            # One batched gender pass for every box this sample may classify
            # (FG candidates + locked-track rechecks): all faces of the frame
            # go through the GPU together; classify() below hits the cache.
            if style == "live" and hasattr(classifier, "prefetch"):
                pf_boxes = [b for b, _ in dets]
                for j, (b, _c) in enumerate(dets_all):
                    pi = mapping_all[j] if j < len(mapping_all) else -1
                    if pi < 0 or b in pf_boxes:
                        continue
                    a_ = active[pi]
                    recheck_due = (a_.misses > 0 or (a_.refreshes + 1)
                                   % LOCK_RECHECK_EVERY == 0)
                    if a_.confirms >= LIVE_LOCKED_NEED and recheck_due:
                        pf_boxes.append(b)
                if pf_boxes:
                    classifier.prefetch(frame, pf_boxes)

            new_active: list[ActiveBlur] = []
            boxes = [b for b, _ in dets]
            # Map FG dets → previous actives (by nearest locked/all match).
            mapping = match_active(active, boxes) if active and boxes else (
                [-1] * len(boxes))

            kept_uids = set()
            have_locked = any(a.confirms >= LIVE_LOCKED_NEED for a in active)
            new_gendered = 0

            # 1) Refresh locked tracks from full YOLO set.
            matched_active_idx: set[int] = set()
            vetoed_uids: set[int] = set()   # lock ended by a Man recheck
            if style == "live" and active:
                for j, (box, conf) in enumerate(dets_all):
                    prev_i = mapping_all[j] if j < len(mapping_all) else -1
                    if prev_i < 0:
                        continue
                    a = active[prev_i]
                    if a.confirms < LIVE_LOCKED_NEED:
                        continue
                    if a.uid in kept_uids or a.uid in vetoed_uids:
                        continue
                    refreshes = a.refreshes + 1
                    if a.misses > 0 or refreshes % LOCK_RECHECK_EVERY == 0:
                        rc_crop = extract_face_or_person(
                            classifier, frame, box, style)
                        rc_label, rc_conf = classifier.classify(rc_crop)
                        audits[a.uid].add_vote(rc_label, rc_conf, idx,
                                               rc_crop, None)
                        if rc_label == "Man" and rc_conf >= LOCK_MAN_VETO:
                            # identity switch onto a man: end the blur at
                            # the last frame before this sample, no pad
                            vetoed_uids.add(a.uid)
                            matched_active_idx.add(prev_i)
                            if a.uid in open_seg:
                                close_uid(a.uid, idx - 1, a.box,
                                          end_pad=False)
                            audits[a.uid].decision += (
                                f"; lock ended @f{idx} (Man recheck "
                                f"P={rc_conf:.2f})")
                            continue
                    matched_active_idx.add(prev_i)
                    kept_uids.add(a.uid)
                    blur_box = box
                    new_active.append(ActiveBlur(
                        a.uid, blur_box, _roi_patch(frame, blur_box),
                        a.confirms, misses=0, refreshes=refreshes))
                    open_or_extend(a.uid, idx, blur_box, conf)

                # Hold unmatched locked boxes (don't drop on one miss).
                for i, a in enumerate(active):
                    if a.uid in kept_uids or a.uid in vetoed_uids \
                            or a.confirms < LIVE_LOCKED_NEED:
                        continue
                    miss = a.misses + 1
                    if miss > LIVE_HOLD_MISSES:
                        if a.uid in open_seg:
                            close_uid(a.uid, idx - 1, a.box)
                        continue
                    kept_uids.add(a.uid)
                    new_active.append(ActiveBlur(
                        a.uid, a.box, a.last_patch, a.confirms, misses=miss))

            # 2) Gender FG boxes for new / unlocked tracks.
            for j, (box, conf) in enumerate(dets):
                prev_i = mapping[j] if j < len(mapping) else -1
                need = LIVE_LOCKED_NEED

                if prev_i >= 0 and (active[prev_i].uid in kept_uids
                                    or active[prev_i].uid in vetoed_uids):
                    # Already refreshed as locked above, or the lock was
                    # just ended by a Man recheck on this very box.
                    continue

                if prev_i >= 0:
                    uid = active[prev_i].uid
                    audit = audits[uid]
                    prev_confirms = active[prev_i].confirms
                    ok_blur, blur_box, note = classify_blur_worthy(
                        frame, box, conf, classifier, style, args,
                        W, H, audit, idx)
                    if style == "live" and not ok_blur:
                        _record_candidate(bg_candidates, uid, idx, box,
                                          conf, None, W, H,
                                          fps, audit)
                    if not ok_blur:
                        if uid in open_seg:
                            close_uid(uid, idx - 1, blur_box)
                        continue
                    confirms = prev_confirms + 1
                    if confirms < need:
                        new_active.append(ActiveBlur(
                            uid, blur_box, _roi_patch(frame, blur_box),
                            confirms))
                        audit.decision = (
                            f"pending live confirm {confirms}/{need} "
                            f"({note})")
                        continue
                    if style == "live":
                        audit.decision = (
                            f"blur (sparse live x{confirms}: {note})")
                else:
                    if (style == "live" and have_locked
                            and new_gendered >= LIVE_FG_NEW_WHEN_ACTIVE):
                        continue
                    uid = next_uid
                    next_uid += 1
                    audit = TrackAudit(uid=uid, first_frame=idx, last_frame=idx)
                    audits[uid] = audit
                    ok_blur, blur_box, note = classify_blur_worthy(
                        frame, box, conf, classifier, style, args,
                        W, H, audit, idx)
                    if style == "live":
                        new_gendered += 1
                        if not ok_blur:
                            _record_candidate(bg_candidates, uid, idx, box,
                                              conf, None, W, H,
                                              fps, audit)
                    if not ok_blur:
                        continue
                    confirms = 1
                    if confirms < need:
                        new_active.append(ActiveBlur(
                            uid, blur_box, _roi_patch(frame, blur_box),
                            confirms))
                        audit.decision = (
                            f"pending live confirm {confirms}/{need} ({note})")
                        continue
                    if style == "live":
                        audit.decision = (
                            f"blur (sparse live x{confirms}: {note})")

                kept_uids.add(uid)
                patch = _roi_patch(frame, blur_box)
                new_active.append(ActiveBlur(uid, blur_box, patch, confirms))
                open_or_extend(uid, idx, blur_box, conf)

            # close unlocked actives that disappeared
            for a in active:
                if a.uid not in kept_uids and a.uid in open_seg:
                    close_uid(a.uid, idx - 1, a.box)

            active = new_active
            if hasattr(classifier, "clear_prefetch"):
                classifier.clear_prefetch()
            have_locked = any(a.confirms >= LIVE_LOCKED_NEED for a in active)
            if not active:
                n_skips += 1
                # first SCENE_BURST_SEC of every shot: sample densely so a
                # woman whose face is unreadable on the cut frame is caught
                # within ~0.25 s, not after a full empty-skip second
                next_detect = idx + (scene_burst_step if idx < burst_until
                                     else empty_skip)
            elif have_locked:
                next_detect = idx + after_lock_every
            else:
                next_detect = idx + active_every

        elif active:
            # reuse boxes: extend open segments implicitly by not closing
            pass

        if do_thumb:
            prev_thumb = thumb
        idx += 1
        pbar.update(1)

    close_all(idx - 1)
    pbar.close()

    # Segments are only opened for confirmed blur-worthy hits.
    seg_uids = {s.uid for s in segments}
    for uid, a in audits.items():
        if uid in seg_uids and not a.decision.startswith("blur"):
            a.decision = f"blur (sparse) {a.wd14_note or ''}".strip()
        elif a.decision == "open":
            a.decision = f"skip (sparse: never confirmed fitna/woman)"

    kept = list(segments)
    # behind-candidates ride along in the returned list's metadata: they are
    # NOT blur segments yet — video_blur pulls them via detect's return
    # attribute so behind_recall can review them with the appearance model.
    global _LAST_BEHIND_CANDIDATES
    _LAST_BEHIND_CANDIDATES = list(bg_candidates)
    kept.sort(key=lambda s: s.start)
    merged: list[Segment] = []
    for s in kept:
        if merged and merged[-1].uid == s.uid and s.start <= merged[-1].end + 1:
            last = merged[-1]
            merged[-1] = Segment(last.uid, last.start, max(last.end, s.end),
                                 last.box0, s.box1, max(last.conf, s.conf))
        else:
            merged.append(s)

    import json
    anime_policy = {
        "schedule": "sparse",
        "empty_skip_sec": EMPTY_SKIP_SEC,
        "active_resample_sec": ACTIVE_RESAMPLE_SEC,
        "require_fitna": ANIME_REQUIRE_FITNA,
        "min_fitna": ANIME_MIN_FITNA,
    } if style == "anime" else {"schedule": "sparse"}

    doc = {
        "policy": {
            "mode": args.gender_mode,
            "style": style,
            "schedule": "sparse",
            "fail_open": True,
            "anime": anime_policy if style == "anime" else None,
            "gender_threshold": args.gender_threshold,
            "scene_boundaries": len(_SCENE_BOUNDS),
            "segment_pad_sec": float(seg_pad) / fps if seg_pad else 0.0,
        },
        "classifier_calls": getattr(classifier, "count", 0),
        "classifier_errors": getattr(classifier, "errors", 0),
        "sparse_stats": {
            "detect_calls": n_detects,
            "empty_skip_cycles": n_skips,
            "frames": idx - int(start_frame),
        },
        "tracks": [],
    }
    for uid in sorted(audits):
        a = audits[uid]
        w, m = a.votes.get("Woman", 0), a.votes.get("Man", 0)
        doc["tracks"].append({
            "track_id": uid,
            "frames_seen": a.detections,
            "first_frame": a.first_frame,
            "last_frame": a.last_frame,
            "votes": {"Woman": w, "Man": m, "uncertain": a.votes.get("uncertain", 0)},
            "wd14": a.wd14_note or None,
            "decision": a.decision,
        })
    _LAST_DOC = doc
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)

    n_blur = sum(1 for t in doc["tracks"] if str(t["decision"]).startswith("blur"))
    print(f"Tracks: {len(audits)} | blurred: {n_blur} | skipped: {len(audits) - n_blur}")
    print(f"Sparse detect calls: {n_detects} / {idx} frames "
          f"({100.0 * n_detects / max(1, idx):.1f}% frames classified)")
    print(f"Audit JSON: {audit_out}")
    return merged
