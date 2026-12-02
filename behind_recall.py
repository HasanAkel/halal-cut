"""Behind/appearance recall: blur large FG persons whose faces are not visible.

Hole being closed: a woman seen FROM BEHIND has no detectable face -> YuNet
misses -> vote uncertain -> blur skipped. Recall priority says cover her,
while clear men must never be blurred.

Where this runs: AFTER detect + cleanup. detect_pass_sparse records every
FG person whose gender did NOT confirm (no face / uncertain, not a hard Man
veto) as a *candidate segment* (sparse_detect.get_behind_candidates()). The
2:50 back-of-head woman in the wedding clip is exactly such a chain of
single-sample detections; cleanup never even saw her.

Grouping: candidate pieces within 1.5 s and ~150 px of each other are one
PERSON-GROUP (tracks flicker when detection is intermittent). Each group is
reviewed with the appearance check on up to 3 frames spread over its span:

  * OpenCLIP ViT-B-32 zero-shot (batched): woman-vs-man "seen from behind"
    + hair + dress prompts; hair/skirt heuristics add up to +0.15
  * any male-leaning vote -> whole group SKIPPED (men never blurred)
  * blur requires >=2 female votes, or 1 vote with score >= 0.70
  * ambiguous groups stay skipped — uncertainty never blurs

Output: extra Segments (union box over the group span, one per accepted
group) + stats dict that is copied into the audit JSON.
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


def _center(box) -> tuple[float, float]:
    return (float(box[0]) + float(box[2]) / 2.0,
            float(box[1]) + float(box[3]) / 2.0)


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


def _frames_for_group(group: list[Segment]) -> list[tuple[int, tuple]]:
    """Up to VOTES_PER_GROUP (frame_idx, box) samples spread over the span."""
    start = min(s.start for s in group)
    end = max(s.end for s in group)
    picks = sorted({start, (start + end) // 2, end})[:VOTES_PER_GROUP]
    out = []
    for fidx in picks:
        # piece whose span is nearest fidx
        sg = min(group, key=lambda g: min(abs(fidx - g.start),
                                          abs(fidx - g.end)))
        t = 0.0 if sg.end <= sg.start else (
            min(1.0, max(0.0, (fidx - sg.start) / (sg.end - sg.start))))
        box = tuple(float(np.interp(t, [0, 1], [sg.box0[i], sg.box1[i]]))
                    for i in range(4))
        out.append((int(fidx), box))
    return out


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


def behind_recall_segments(
    src: Path,
    kept_segments: list[Segment],
    candidate_segments: list[Segment],
    W: int,
    H: int,
    fps: float,
    next_uid: int,
) -> tuple[list[Segment], int, dict]:
    """Return (kept + behind-blur segments, next_uid_after, stats).

    `candidate_segments` come from sparse_detect.get_behind_candidates().
    Groups are reviewed with the batched appearance check; accepted groups
    become blur Segments with fresh uids starting at `next_uid`.
    """
    import appearance_gender as ag

    stats: dict = {
        "groups": 0, "female": 0, "male": 0, "uncertain": 0, "skipped_small": 0,
        "added_segments": 0, "per_group": [],
        "engine": ag.audit_summary(),
    }
    if not candidate_segments:
        return kept_segments, next_uid, stats

    kept_uids = {s.uid for s in kept_segments}
    groups = group_candidates(candidate_segments, fps)
    stats["groups"] = len(groups)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"behind_recall: cannot open {src}")

    # collect all (group_idx, frame_idx, box, crop) first, then ONE batched
    # CLIP pass over every crop.
    jobs: list[tuple[int, int, tuple, np.ndarray]] = []
    for gi, group in enumerate(groups):
        f0 = min(s.start for s in group)
        f1 = max(s.end for s in group)
        area_frac = 0.0
        for fidx, box in _frames_for_group(group):
            af = (box[2] * box[3]) / float(W * H or 1)
            area_frac = max(area_frac, af)
            if af < 0.015:
                continue   # FG-sized people only
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok:
                continue
            crop = _clamp_crop(frame, box)
            if crop is None or crop.shape[0] < 40 or crop.shape[1] < 40:
                continue
            jobs.append((gi, fidx, box, crop))
        if area_frac > 0 and area_frac < 0.015:
            stats["skipped_small"] += 1

    crops = [j[3] for j in jobs]
    verdicts: list[tuple[str, float, dict]] = []
    if crops:
        try:
            heurs = [ag.hair_heuristics(ag.upper_body_crop(c)) for c in crops]
            embs = ag.encode_crops(crops)
            for e, h in zip(embs, heurs):
                verdicts.append(ag.verdict_from_emb(e, h))
        except Exception as e:
            stats["engine_error"] = f"{type(e).__name__}: {e}"
            verdicts = [("uncertain", 0.0, {"error": str(e)})] * len(crops)

    # per-group vote tally
    group_votes: dict[int, list[tuple[str, float]]] = {}
    for (gi, _f, _b, _c), (v, s, _d) in zip(jobs, verdicts):
        group_votes.setdefault(gi, []).append((v, s))

    added: list[Segment] = []
    uid = next_uid
    for gi, group in enumerate(groups):
        f0 = min(s.start for s in group)
        f1 = max(s.end for s in group)
        votes = group_votes.get(gi, [])
        kinds = [v for v, _s in votes]
        n_f = kinds.count("female")
        n_m = kinds.count("male")
        best = max((s for v, s in votes if v == "female"), default=0.0)
        entry = {"group": gi, "span": [int(f0), int(f1)],
                 "sec": [round(f0 / fps, 1), round(f1 / fps, 1)],
                 "votes": kinds, "best_score": round(best, 3)}
        if n_m >= 1:
            stats["male"] += 1
            entry["verdict"] = "male-leaning (skip)"
        elif n_f >= 2 or (n_f == 1 and best >= ONE_VOTE_SCORE):
            x0 = min(min(s.box0[0], s.box1[0]) for s in group)
            y0 = min(min(s.box0[1], s.box1[1]) for s in group)
            x1 = max(max(s.box0[0] + s.box0[2], s.box1[0] + s.box1[2])
                     for s in group)
            y1 = max(max(s.box0[1] + s.box0[3], s.box1[1] + s.box1[3])
                     for s in group)
            union = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
            added.append(Segment(uid, int(f0), int(f1), union, union, 1.0))
            entry["verdict"] = "FEMALE -> BLUR"
            entry["uid"] = uid
            uid += 1
            stats["female"] += 1
        else:
            stats["uncertain"] += 1
            entry["verdict"] = "ambiguous (skip)"
        stats["per_group"].append(entry)

    cap.release()
    out = list(kept_segments)
    for s in added:
        if s.uid not in kept_uids:
            out.append(s)
    stats["added_segments"] = len(added)
    return out, uid, stats


def patch_audit(audit_out: Path, stats: dict) -> None:
    """Write behind-recall stats into the audit JSON."""
    if not audit_out.is_file():
        return
    doc = json.loads(audit_out.read_text(encoding="utf-8"))
    doc["behind_recall"] = stats
    audit_out.write_text(json.dumps(doc, indent=2), encoding="utf-8")


if __name__ == "__main__":
    print("use via video_blur.py (runs after cleanup when "
          "--behind-recall, default on)")
