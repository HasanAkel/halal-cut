"""Final MAN GUARD: the last check before anything is blurred.

Every blur segment (detect, recall/salvage, focus) is a box that moves over
time; on long or held segments the person inside the box can change (a man
walks into a woman's old spot, a track switches identity). Godfather v7:
salvage/recall segments ended on men at 77 s and 79.8 s and blurred them.

The guard samples every segment every GUARD_STEP_SEC (plus both ends),
INCLUDING the blur hold after its end (the hold is converted into explicit
checked frames and the pass-2 hold is then disabled for that segment).
Each sample's box crop goes through the fused deepface + CLIP gender
classifier (batched, GPU when available). A sample whose owned face is a
confident Man marks that point bad; every interval touching a bad sample is
removed, so blur never spans a moment where a man was seen in the box.

Man evidence = an owned face the fused classifier calls Man (P >= 0.85),
OR no Woman face plus a STRONGLY male whole-body appearance (OpenCLIP
p_female <= 0.12: suit / trousers / short hair) - men seen from behind have no face to check.
Uncertain samples keep the blur; only positive male evidence removes it.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

GUARD_STEP_SEC = 0.5
GUARD_MAN_P = 0.85
# whole-body CLIP p_female at/below this (with no Woman face) = a man seen
# from behind. Godfather: men from behind 0.003-0.09; women whose faces were
# turned away 0.28-0.47 (a 'male-leaning' cut at ~0.44 removed the bride
# and the 1:40 woman).
GUARD_BODY_MALE_P = 0.12


def _box_at(s, f: int) -> tuple:
    if s.end <= s.start:
        return s.box0
    t = min(1.0, max(0.0, (f - s.start) / (s.end - s.start)))
    return tuple(s.box0[i] + t * (s.box1[i] - s.box0[i]) for i in range(4))


def _body_p_female(crops: list) -> list[float]:
    """OpenCLIP whole-person appearance P(female) per crop (0.5 = no
    information on any failure)."""
    try:
        import appearance_gender as ag
        embs = ag.encode_crops(crops)
        out = []
        for e, c in zip(embs, crops):
            _v, _s, det = ag.verdict_from_emb(
                e, ag.hair_heuristics(ag.upper_body_crop(c)))
            out.append(float(det.get("p_female", 0.5)))
        return out
    except Exception:
        return [0.5] * len(crops)


def _shape_vetoes(frame, segs: list, f: int, pad: float) -> list[bool]:
    """video_blur._target_vetoes on the exact masks pass 2 would draw for
    these segments at frame f (seg silhouettes / box fallback minus
    unverified neighbours)."""
    try:
        import video_blur as vb
        H, W = frame.shape[:2]
        boxes = [vb.pad_box(_box_at(s, min(f, s.end)), pad, W, H) for s in segs]
        assigned, forbidden = vb._person_masks(frame, boxes, pad=pad)
        faces = vb._yunet_faces_cached(frame)
        masks = [vb._clip_forbidden(vb._feather_mask(assigned.get(i)), forbidden)
                 if assigned.get(i) is not None
                 else vb._box_mask(boxes[i], forbidden, W, H)
                 for i in range(len(boxes))]
        return vb._target_vetoes(frame, masks, faces)
    except Exception:
        return [False] * len(segs)


def _split_at_end(s, a: int, b: int) -> list:
    """Sub-segment [a, b] of `s` that keeps its true motion: moving part
    up to s.end (box0 -> box1 interpolation preserved), then a STATIC piece
    for the verified hold beyond s.end. All marked no_hold."""
    out = []
    if a <= s.end:
        e = min(b, s.end)
        out.append(replace(s, start=a, end=e, box0=_box_at(s, a),
                           box1=_box_at(s, e), no_hold=True))
    if b > s.end:
        a2 = max(a, s.end + 1)
        out.append(replace(s, start=a2, end=b, box0=s.box1, box1=s.box1,
                           no_hold=True))
    return out


def guard_segments(src, segments: list, fps: float, total: int,
                   bounds: list[int] | None, hold_sec: float,
                   pad: float = 0.06) -> tuple[list, dict]:
    from common import iter_frames
    from scene_cuts import scene_of
    from video_blur import GenderClassifier, pad_box

    step = max(1, int(round(GUARD_STEP_SEC * fps)))
    hold = int(round(hold_sec * fps))
    last = (total - 1) if total else 10 ** 9
    plans = []   # (segment, explicit_end, [sample frames])
    want: dict[int, list[tuple[int, int]]] = {}
    for si, s in enumerate(segments):
        end = s.end + hold
        if bounds:
            _s0, s1 = scene_of(s.start, bounds)
            end = min(end, s1 - 1)
        end = max(s.end, min(end, last))
        frames = sorted(set(range(s.start, end + 1, step)) | {s.start, end})
        plans.append((s, end, frames))
        for k, f in enumerate(frames):
            want.setdefault(f, []).append((si, k))

    clf = GenderClassifier(0.80)
    bad: dict[tuple[int, int], float] = {}
    n_samples = n_face = n_body = n_shape = 0
    for f, frame in iter_frames(src, want.keys()):
        H, W = frame.shape[:2]
        items, crops = [], []
        for si, k in want[f]:
            s = plans[si][0]
            b = pad_box(_box_at(s, min(f, s.end)), pad, W, H)
            crop = clf.person_crop(frame, b)
            if crop.size == 0:
                continue
            items.append((si, k))
            crops.append(crop)
        if not crops:
            continue
        face_res = clf.classify_many(crops)
        body = _body_p_female(crops)
        # pixel-level TARGET check (same as the blur pass, but BEFORE any
        # frame is written): is the silhouette that would be blurred a man?
        tgt = _shape_vetoes(frame, [plans[si][0] for si, _k in items], f, pad)
        for (si, k), v in zip(items, tgt):
            if v:
                bad[(si, k)] = 0.0
                n_shape += 1
        for (si, k), (lab, p), pf in zip(items, face_res, body):
            n_samples += 1
            if lab == "Man" and p >= GUARD_MAN_P:
                bad[(si, k)] = p
                n_face += 1
            elif lab != "Woman" and pf <= GUARD_BODY_MALE_P:
                # no Woman face visible and the BODY looks male (suit,
                # trousers, short hair from behind): a man seen from the
                # back / side. Godfather 7.0 s and 72.4 s.
                bad[(si, k)] = 0.0
                n_body += 1

    out: list = []
    trimmed = removed = 0
    report = []
    for si, (s, end, frames) in enumerate(plans):
        flags = [(si, k) in bad for k in range(len(frames))]
        if not any(flags):
            # whole span incl. hold verified: blur it explicitly, no extra hold
            out.extend(_split_at_end(s, s.start, end))
            continue
        pieces = []
        if len(frames) == 1:
            pieces = []
        else:
            run_start = None
            for k in range(len(frames) - 1):
                ok = not flags[k] and not flags[k + 1]
                if ok and run_start is None:
                    run_start = frames[k]
                if not ok and run_start is not None:
                    pieces.append((run_start, frames[k]))
                    run_start = None
            if run_start is not None:
                pieces.append((run_start, frames[-1]))
        report.append({"uid": s.uid, "sec": [round(s.start / fps, 2),
                                             round(end / fps, 2)],
                       "man_at_sec": [round(frames[k] / fps, 2)
                                      for k in range(len(frames)) if flags[k]],
                       "kept_sec": [[round(a / fps, 2), round(b / fps, 2)]
                                    for a, b in pieces]})
        if not pieces:
            removed += 1
            continue
        trimmed += 1
        for a, b in pieces:
            out.extend(_split_at_end(s, a, b))
    stats = {"segments_in": len(segments), "samples": n_samples,
             "man_samples": len(bad), "man_by_face": n_face,
             "man_by_body": n_body, "man_by_shape": n_shape, "segments_trimmed": trimmed,
             "segments_removed": removed, "step_sec": GUARD_STEP_SEC,
             "details": report}
    return out, stats
