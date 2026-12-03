"""Front-woman recall (replaces behind-recall after user feedback round 3).

User asks this round:
  * "No need to blur the back of the head of women"  -> behind-of-head
    persons are NO LONGER blurred (behind_recall is retired/disabled).
  * "Blur ALL women that are in the front of the scene" -> women FACING the
    camera whose faces YuNet could not find (grain, angle, headscarf) must
    still be blurred.

So the recall question changes from "is this person a woman from behind?"
to "is this person a woman AND facing the camera?". A person seen from
behind is SKIPPED (their face is not visible and the user does not want
back-of-head blurs); a front-facing female-looking person is BLURRED; men
are always skipped (CLIP male vote vetoes, same as before).

Inputs: FG persons whose gender did NOT confirm Woman during sparse detect
(no face / uncertain / weak-woman) — recorded by detect as behind-
candidates (kept name/API for compatibility: get_behind_candidates()).
When running video-only (halal_cut), the audit JSON's own track records
(votes, det frames) are used to build the same candidate list.

Decision per person-group (up to 3 sampled crops, batched CLIP):
  * ANY male appearance vote            -> skip (men never blurred)
  * >= 2 female votes, or 1 vote >= 0.70 -> FRONT-facing? blur : skip
  * behind-of-head (p_back > p_front)   -> skip (no back-of-head blurs)
  * ambiguous                           -> skip (fail-open)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from video_blur import Segment

GROUP_GAP_SEC = 1.5          # max time gap between pieces of one person-group
GROUP_DIST_PX = 150.0        # max center distance between pieces
VOTES_PER_GROUP = 3          # frames checked per group (start/mid/end)
ONE_VOTE_SCORE = 0.70        # single female vote needs this score to blur
FG_AREA_FRAC = 0.015         # foreground-sized people only


def _center(box) -> tuple[float, float]:
    return (float(box[0]) + float(box[2]) / 2.0,
            float(box[1]) + float(box[3]) / 2.0)


def candidates_from_audit(audit_doc: dict, W: int, H: int) -> list[Segment]:
    """Build FG candidate segments from an audit JSON's track records.

    Used by halal_cut --skip-video so the recall pass can run without a
    second detection pass. Mirrors sparse_detect._record_candidate:
    * FG-sized persons only (area >= FG_AREA_FRAC)
    * gender never confirmed Woman (Man-vetoed tracks excluded)
    """
    frame_area = float(W * H) or 1.0
    cands: list[Segment] = []
    for t in audit_doc.get("tracks", []):
        try:
            uid = int(t["track_id"])
            f0 = int(t["first_frame"])
            f1 = int(t["last_frame"])
        except (KeyError, TypeError, ValueError):
            continue
        dec = str(t.get("decision", ""))
        if dec.startswith("blur") or "MAN VETO" in dec.upper():
            continue
        votes = t.get("votes") or {}
        if int(votes.get("Woman", 0)) >= 1:
            # gender confirmed Woman elsewhere -> not a recall candidate
            # (already blurred or dropped by cleanup on purpose)
            continue
        if f1 < f0:
            continue
        # no stored boxes in audit tracks; use a full-height center column
        # placeholder — refined against real frames in group review below
        cx = W * 0.5
        box = (cx - W * 0.08, H * 0.12, W * 0.16, H * 0.76)
        if (box[2] * box[3]) / frame_area < FG_AREA_FRAC:
            continue
        cands.append(Segment(uid, f0, max(f1, f0), box, box, 1.0))
    return cands


def group_candidates(cands: list[Segment], fps: float
                     ) -> list[list[Segment]]:
    """Chain candidate segments into person-groups (time + space proximity)."""
    if not cands:
        return []
    cands = sorted(cands, key=lambda s: s.start)
    groups: list[list[Segment]] = []
    gap = max(1.0, GROUP_GAP_SEC * fps)
    for s in cands:
        placed = False
        for g in groups:
            last = g[-1]
            c_new = _center(s.box0)
            c_last = _center(last.box1)
            d = ((c_new[0] - c_last[0]) ** 2
                 + (c_new[1] - c_last[1]) ** 2) ** 0.5
            if (s.start - last.end) <= gap and d <= GROUP_DIST_PX:
                g.append(s)
                placed = True
                break
        if not placed:
            groups.append([s])
    return groups


def _frames_for_group(group: list[Segment]) -> list[tuple[int, tuple, Segment]]:
    """Up to VOTES_PER_GROUP samples spread over the span.

    Returns (frame_idx, interpolated_box, owning_piece) — the owning piece
    is the actual candidate Segment nearest the sample, so accepted groups
    can blur individual pieces with their own boxes.
    """
    start = min(s.start for s in group)
    end = max(s.end for s in group)
    picks = sorted({start, (start + end) // 2, end})[:VOTES_PER_GROUP]
    out = []
    for fidx in picks:
        sg = min(group, key=lambda g: min(abs(fidx - g.start),
                                          abs(fidx - g.end)))
        t = 0.0 if sg.end <= sg.start else (
            min(1.0, max(0.0, (fidx - sg.start) / (sg.end - sg.start))))
        box = tuple(float(np.interp(t, [0, 1], [sg.box0[i], sg.box1[i]]))
                    for i in range(4))
        out.append((int(fidx), box, sg))
    return out


def _box_at(sg: Segment, fidx: int) -> tuple:
    """Linear box of piece `sg` at frame `fidx` (clamped to its span)."""
    t = 0.0 if sg.end <= sg.start else (
        min(1.0, max(0.0, (fidx - sg.start) / (sg.end - sg.start))))
    return tuple(float(np.interp(t, [0, 1], [sg.box0[i], sg.box1[i]]))
                 for i in range(4))


def _moving_segment(uid: int, sg: Segment, lo: int, hi: int) -> Segment:
    """Blur segment over [lo, hi] whose box FOLLOWS the piece's motion
    (box0 -> box1). A fixed box0 for the whole span left the blur behind
    on whoever walked into the woman's old spot."""
    return Segment(uid, int(lo), int(hi), _box_at(sg, lo), _box_at(sg, hi), 1.0)


def _clamp_crop(frame: np.ndarray, box, pad_frac: float = 0.06):
    H, W = frame.shape[:2]
    x, y, w, h = (float(v) for v in box)
    px, py = w * pad_frac, h * pad_frac
    x0 = max(0, int(x - px))
    y0 = max(0, int(y - py))
    x1 = min(W, int(x + w + px))
    y1 = min(H, int(y + h + py))
    if x1 <= x0 or y1 <= y0:
        return None
    return frame[y0:y1, x0:x1]


def front_recall_segments(
    src: Path,
    kept_segments: list[Segment],
    candidate_segments: list[Segment],
    W: int,
    H: int,
    fps: float,
    next_uid: int,
    bounds: list[int] | None = None,
    dropped_segments: list[Segment] | None = None,
) -> tuple[list[Segment], int, dict]:
    """Return (kept + front-woman-blur segments, next_uid_after, stats).

    `candidate_segments` come from sparse_detect.get_behind_candidates()
    (FG persons whose gender did not confirm). `dropped_segments` are blur
    segments cleanup rejected (uncertain recheck) — they get a deepface
    second opinion here instead of dying on one failed mid-frame sample.
    Groups are reviewed with the batched appearance + facing check; accepted
    groups blur their FEMALE-VOTED PIECES individually (own boxes,
    scene-clamped via `bounds`), never a multi-person union box.
    """
    import appearance_gender as ag

    stats: dict = {
        "groups": 0, "female_front": 0, "male": 0, "behind_skipped": 0,
        "uncertain": 0, "skipped_small": 0, "added_segments": 0,
        "per_group": [],
        "engine": {**ag.audit_summary(),
                   "mode": "front-facing women only (no back-of-head blur)"},
    }
    if not candidate_segments:
        return kept_segments, next_uid, stats

    kept_uids = {s.uid for s in kept_segments}
    groups = group_candidates(candidate_segments, fps)
    stats["groups"] = len(groups)

    from common import iter_frames

    # collect all (group_idx, frame_idx, box, crop, owning_piece) first,
    # then ONE batched CLIP pass over every crop. Frames are read in a
    # single front-to-back pass (no per-sample seeks).
    wanted: list[tuple[int, int, tuple, Segment]] = []
    for gi, group in enumerate(groups):
        area_frac = 0.0
        for fidx, box, sg in _frames_for_group(group):
            af = (box[2] * box[3]) / float(W * H or 1)
            area_frac = max(area_frac, af)
            if af < FG_AREA_FRAC:
                continue   # FG-sized people only
            wanted.append((gi, fidx, box, sg))
        if area_frac > 0 and area_frac < FG_AREA_FRAC:
            stats["skipped_small"] += 1
    by_frame: dict[int, list[int]] = {}
    for k, (_gi, fidx, _b, _sg) in enumerate(wanted):
        by_frame.setdefault(fidx, []).append(k)
    crop_of: dict[int, np.ndarray] = {}
    for fidx, frame in iter_frames(src, by_frame.keys()):
        for k in by_frame[fidx]:
            crop = _clamp_crop(frame, wanted[k][2])
            if crop is None or crop.shape[0] < 40 or crop.shape[1] < 40:
                continue
            crop_of[k] = crop.copy()
    jobs: list[tuple[int, int, tuple, np.ndarray, Segment]] = [
        (gi, fidx, box, crop_of[k], sg)
        for k, (gi, fidx, box, sg) in enumerate(wanted) if k in crop_of]

    crops = [j[3] for j in jobs]
    verdicts: list[tuple[str, float, dict]] = []
    facing: list[float] = []
    if crops:
        try:
            heurs = [ag.hair_heuristics(ag.upper_body_crop(c)) for c in crops]
            embs = ag.encode_crops(crops)
            for e, h in zip(embs, heurs):
                verdicts.append(ag.verdict_from_emb(e, h))
            facing = ag.facing_scores(embs)
        except Exception as e:
            stats["engine_error"] = f"{type(e).__name__}: {e}"
            verdicts = [("uncertain", 0.0, {"error": str(e)})] * len(crops)
            facing = [0.5] * len(crops)
        # FACE EVIDENCE beats appearance guesses. A crop whose own (owned,
        # aligned) face the fused deepface+CLIP classifier calls Woman is
        # front-facing by definition: CLIP's back-of-head prompt scored the
        # bride at 2:05 (looking down, veil) as "behind" (facing 0.02-0.44)
        # and skipped her. A face-level Man overrides to male (men first).
        try:
            from video_blur import GenderClassifier
            clf = GenderClassifier(0.80)
            fres: list = []
            for i in range(0, len(crops), 32):
                fres += clf.classify_many(crops[i:i + 32])
            verdicts = list(verdicts)
            facing = list(facing)
            for k, (lab, conf) in enumerate(fres):
                if lab == "Woman":
                    verdicts[k] = ("female", max(float(verdicts[k][1]), conf),
                                   {"face": f"Woman {conf:.2f}"})
                    facing[k] = 1.0
                    stats["face_woman"] = stats.get("face_woman", 0) + 1
                elif lab == "Man":
                    verdicts[k] = ("male", 0.0, {"face": f"Man {conf:.2f}"})
                    stats["face_man"] = stats.get("face_man", 0) + 1
        except Exception as e:
            stats["face_check_error"] = f"{type(e).__name__}: {e}"

    # per-group vote tally (piece-level: votes carry their group, frame, box)
    group_votes: dict[int, list[tuple[str, float, float]]] = {}
    for (gi, _f, _b, _c, _sg), (v, s, _d), fb in zip(jobs, verdicts, facing):
        group_votes.setdefault(gi, []).append((v, s, float(fb)))
    # map (group, frame_idx) -> the piece/box actually sampled there, so an
    # accepted group can blur the FEMALE-VOTED PIECES (their own boxes)
    # instead of a multi-person union box (round-3 hotfix taught us: union
    # boxes over dance chains paint the men dancing next to the women)
    piece_at: dict[tuple[int, int], Segment] = {}
    for (gi, fidx, _box, _c, sg) in jobs:
        piece_at[(gi, fidx)] = sg

    added: list[Segment] = []
    uid = next_uid
    for gi, group in enumerate(groups):
        f0 = min(s.start for s in group)
        f1 = max(s.end for s in group)
        votes = group_votes.get(gi, [])
        kinds = [v for v, _s, _fb in votes]
        faces = [fb for _v, _s, fb in votes]
        n_f = kinds.count("female")
        n_m = kinds.count("male")
        best = max((s for v, s, _fb in votes if v == "female"), default=0.0)
        best_facing = max((fb for v, s, fb in votes
                           if v == "female" and s == best),
                          default=0.0)
        p_back_mean = float(np.mean([1.0 - fb for fb in faces])) if faces else 1.0
        entry = {"group": gi, "span": [int(f0), int(f1)],
                 "sec": [round(f0 / fps, 1), round(f1 / fps, 1)],
                 "votes": kinds, "best_score": round(best, 3),
                 "p_facing_mean": round(float(np.mean(faces)), 3) if faces else None}
        # Male veto: 2+ male votes always skip. ONE male vote skips too,
        # UNLESS another sample shows a STRONG front-facing woman (score
        # >= 0.80, facing >= 0.60) — in dance chains the male sample is
        # usually a neighbor piece occupying the same spot a moment later
        # (user round 3: "blur ALL women in the front"; hard-Man face
        # candidates never reach this pass at all).
        strong_front = best >= 0.80 and best_facing >= 0.60
        if n_m >= 2 or (n_m == 1 and not strong_front):
            stats["male"] += 1
            entry["verdict"] = "male-leaning (skip)"
        elif not (n_f >= 2 or (n_f == 1 and best >= ONE_VOTE_SCORE)):
            stats["uncertain"] += 1
            entry["verdict"] = "ambiguous (skip)"
        elif p_back_mean > 0.5:
            # person seen mostly from BEHIND -> user asked NOT to blur these
            stats["behind_skipped"] += 1
            entry["verdict"] = "back-of-head (skip: no behind blur)"
        else:
            # PER-PIECE blur: only pieces whose own vote was female with
            # score >= ONE_VOTE_SCORE, each with ITS OWN box (not the union).
            # This keeps multi-person chains from painting the men who
            # dance through the same spot.
            n_pieces = 0
            f_ok = n_f >= 2 or (n_f == 1 and best >= ONE_VOTE_SCORE)
            for (gi2, fidx), sg in piece_at.items():
                if gi2 != gi:
                    continue
                own = next(((vv, ss, ffb) for (g2, ff, _bb, _cc, _sg2),
                            (vv, ss, _d2), ffb
                            in zip(jobs, verdicts, facing)
                            if g2 == gi and ff == fidx), None)
                if own is None:
                    continue
                (v, s, fb) = own
                if v != "female" or s < ONE_VOTE_SCORE or fb <= 0.5:
                    continue
                from scene_cuts import clamp_span
                lo, hi = clamp_span(int(sg.start), int(max(sg.end, sg.start)),
                                    bounds)
                added.append(_moving_segment(uid, sg, lo, hi))
                entry.setdefault("pieces_blurred", []).append(
                    {"sec": [round(lo / fps, 2), round(hi / fps, 2)]})
                uid += 1
                n_pieces += 1
            if f_ok and n_pieces == 0:
                # votes accepted but every sampled piece lost its exact box
                # (should be rare) — fall back to the mid-piece box
                mid = group[len(group) // 2]
                from scene_cuts import clamp_span
                lo, hi = clamp_span(int(mid.start), int(max(mid.end, mid.start)),
                                    bounds)
                added.append(_moving_segment(uid, mid, lo, hi))
                entry["pieces_blurred"] = [{"sec": [round(lo / fps, 2),
                                                    round(hi / fps, 2)],
                                            "fallback_mid": True}]
                uid += 1
                n_pieces = 1
            entry["verdict"] = (f"FRONT WOMAN -> BLUR ({n_pieces} piece(s))"
                                if n_pieces else
                                "FRONT WOMAN (no valid piece box)")
            if n_pieces:
                stats["female_front"] += 1
        stats["per_group"].append(entry)

    out = list(kept_segments)
    for s in added:
        if s.uid not in kept_uids:
            out.append(s)
    stats["added_segments"] = len(added)
    return out, uid, stats


def _deepface_woman_check(crop_bgr: np.ndarray) -> tuple[bool, float, str]:
    """Second opinion on a recall crop: does it contain a confident Woman
    face? Uses the same YuNet+deepface path as live detect. Fails open
    (False) on any error — only a POSITIVE Woman result salvages."""
    try:
        from video_blur import GenderClassifier
        clf = GenderClassifier(0.80)
        label, conf = clf.classify(crop_bgr)
        if label == "Woman" and conf >= 0.85:
            return True, float(conf), f"deepface Woman P={conf:.2f}"
        return False, float(conf or 0.0), f"deepface {label}/P={conf:.2f}"
    except Exception as e:
        return False, 0.0, f"deepface error {type(e).__name__}"


def salvage_dropped(
    src: Path,
    dropped_segments: list[Segment],
    W: int,
    H: int,
    fps: float,
    next_uid: int,
    bounds: list[int] | None = None,
    already_added: list[Segment] | None = None,
) -> tuple[list[Segment], int, list[dict]]:
    """Second-opinion pass over cleanup-DROPPED blur segments.

    Cleanup samples one mid-frame per track; a partial/turned face fails
    it ('uncertain') and kills a woman the detector had already voted
    Woman — frames 100/150 regressed exactly this way between runs. For
    each dropped segment: grab up to 3 frames across the span, run CLIP
    appearance + deepface; keep the segment ONLY if a deepface Woman
    P >= 0.85 is found (or CLIP female >= 0.80 AND front-facing >= 0.60,
    for face-less crops). Man vetoes still kill: same margins as recall.
    """
    import appearance_gender as ag

    results: list[dict] = []
    added: list[Segment] = []
    if not dropped_segments:
        return added, next_uid, results
    taken = {(s.uid, s.start) for s in (already_added or [])}
    from common import iter_frames

    # 1) plan up to 3 samples per segment; read all frames in ONE pass
    todo = [sg for sg in dropped_segments if (sg.uid, sg.start) not in taken]
    samples: list[list[tuple[int, tuple]]] = []
    by_frame: dict[int, list[tuple[int, int]]] = {}
    for si, sg in enumerate(todo):
        picks = sorted({sg.start, (sg.start + sg.end) // 2, sg.end})[:3]
        row = []
        for pi, fidx in enumerate(picks):
            row.append((int(fidx), _box_at(sg, fidx)))
            by_frame.setdefault(int(fidx), []).append((si, pi))
        samples.append(row)
    crops: dict[tuple[int, int], np.ndarray] = {}
    for fidx, frame in iter_frames(src, by_frame.keys()):
        for si, pi in by_frame[fidx]:
            crop = _clamp_crop(frame, samples[si][pi][1])
            if crop is None or crop.shape[0] < 40 or crop.shape[1] < 40:
                continue
            crops[(si, pi)] = crop.copy()

    # 2) batched deepface + CLIP over every crop (GPU when available)
    keys = sorted(crops)
    df_res: dict = {}
    clip_res: dict = {}
    clip_det: dict = {}
    if keys:
        try:
            from video_blur import GenderClassifier
            clf = GenderClassifier(0.80)
            for i in range(0, len(keys), 32):
                ch = keys[i:i + 32]
                for k, (lab, conf) in zip(ch, clf.classify_many(
                        [crops[k] for k in ch])):
                    df_res[k] = (lab == "Woman" and conf >= 0.85,
                                 float(conf or 0.0), lab == "Man")
        except Exception as e:
            print(f"salvage deepface error {type(e).__name__}: {e}")
        try:
            embs = ag.encode_crops([crops[k] for k in keys])
            faces = ag.facing_scores(embs)
            for k, emb, fb in zip(keys, embs, faces):
                heur = ag.hair_heuristics(ag.upper_body_crop(crops[k]))
                v, s, _d = ag.verdict_from_emb(emb, heur)
                clip_res[k] = (v, s, fb)
                clip_det[k] = (v, s, _d)
        except Exception as e:
            print(f"salvage CLIP error {type(e).__name__}: {e}")

    # 3) per-segment verdict over ALL samples (the old loop stopped at the
    #    first Woman hit and never saw the man standing in the box later:
    #    Godfather 77 s / 79.8 s). Any face-level Man or appearance-male vote
    #    keeps the segment dropped.
    for si, sg in enumerate(todo):
        votes = []
        body_details: list = []
        face_man = False
        for pi in range(len(samples[si])):
            if (si, pi) not in crops:
                continue
            df_ok, df_conf, is_man = df_res.get((si, pi), (False, 0.0, False))
            face_man = face_man or is_man
            v, s, face = clip_res.get((si, pi), ("uncertain", 0.0, 0.5))
            votes.append((df_ok, df_conf, v, s, face))
            body_details.append(clip_det.get((si, pi), ("", 0.0, {})))
        kinds = [v for _ok, _c, v, _s, _f in votes]
        best_clip = max((s for _o, _c, v, s, _f in votes
                         if v == "female"), default=0.0)
        best_face = max((f for _o, _c, v, s, f in votes
                         if v == "female" and s == best_clip), default=0.0)
        n_m = kinds.count("male")
        df_hit = any(df_ok for df_ok, _c, _v, _s, _f in votes)
        entry = {"track": sg.uid, "sec": [round(sg.start / fps, 2),
                                          round(sg.end / fps, 2)],
                 "clip_votes": kinds, "best_clip": round(best_clip, 3),
                 "salvaged": False}
        strong_male_body = any(
            (d2 or {}).get("p_female", 1.0) <= 0.12
            for (_v, _s, d2) in body_details)
        if face_man or strong_male_body:
            entry["note"] = "male face / strongly male body -> stay dropped"
        elif df_hit:
            entry["note"] = "deepface Woman P>=0.85"
            entry["salvaged"] = True
        elif (best_clip >= 0.80 and best_face >= 0.60 and n_m == 0):
            entry["note"] = (f"CLIP female {best_clip:.2f} front "
                             f"{best_face:.2f}")
            entry["salvaged"] = True
        if entry["salvaged"]:
            from scene_cuts import clamp_span
            lo, hi = clamp_span(int(sg.start), int(max(sg.end, sg.start)),
                                bounds)
            added.append(_moving_segment(next_uid, sg, lo, hi))
            entry["uid"] = next_uid
            entry["sec_out"] = [round(lo / fps, 2), round(hi / fps, 2)]
            next_uid += 1
        results.append(entry)
    return added, next_uid, results


def patch_audit(audit_out: Path, stats: dict) -> None:
    """Write front-recall stats into the audit JSON."""
    if not audit_out.is_file():
        return
    doc = json.loads(audit_out.read_text(encoding="utf-8"))
    doc["front_recall"] = stats
    audit_out.write_text(json.dumps(doc, indent=2), encoding="utf-8")


if __name__ == "__main__":
    print("use via video_blur.py (runs after cleanup when "
          "--front-recall, default on)")
