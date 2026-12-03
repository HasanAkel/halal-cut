"""Post-detect cleanup: drop false-positive blur segments.

After sparse/dense detect, re-check each decided blur segment on a mid
(and optional edge) frame. Keep blur ONLY when cleanup confirms Woman
at the gender threshold. Uncertain / Man / no-face / junk geometry → DROP
(fail-open for men: never keep a blur we cannot reconfirm as Woman).

Usage (standalone):
  python cleanup_blur.py --input clip.mp4 --segments segs.json --out kept.json

Wired from video_blur.py after detect (default on; --no-cleanup to skip).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from video_blur import Box, GenderClassifier, Segment


# Geometric junk: half-bodies / random slivers that gender may still misfire on.
MIN_AREA_FRAC = 0.012          # slightly below LIVE_FG (allow mild shrink)
MIN_ASPECT = 0.28              # w/h; reject ultra-thin strips
MAX_ASPECT = 1.35              # reject wide non-person blobs
EDGE_FRAC = 0.02               # reject boxes mostly off-frame / knife-edge
CLEANUP_WOMAN_THR = 0.80       # must reconfirm Woman at least this P


def _interp_box(s: Segment, idx: int) -> Box:
    if s.end <= s.start:
        return s.box0
    t = (idx - s.start) / (s.end - s.start)
    t = min(1.0, max(0.0, t))
    return tuple(
        float(np.interp(t, [0, 1], [s.box0[i], s.box1[i]])) for i in range(4)
    )


def _geometry_ok(box: Box, W: int, H: int) -> tuple[bool, str]:
    x, y, w, h = box
    if w <= 1 or h <= 1:
        return False, "empty box"
    area = (w * h) / float(W * H or 1)
    if area < MIN_AREA_FRAC:
        return False, f"tiny area={area:.4f}"
    aspect = w / max(h, 1.0)
    if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
        return False, f"bad aspect={aspect:.2f}"
    # mostly clipped at frame edge
    if x < -w * 0.25 or y < -h * 0.25:
        return False, "off-frame"
    if x + w > W + w * 0.25 or y + h > H + h * 0.25:
        return False, "off-frame"
    # knife-edge: center too close to left/right border for a full person
    cx = x + w * 0.5
    if cx < W * EDGE_FRAC or cx > W * (1.0 - EDGE_FRAC):
        if area < 0.04:
            return False, "edge sliver"
    return True, "ok"


def cleanup_segments(
    src: Path,
    segments: list[Segment],
    *,
    gender_threshold: float = 0.80,
    style: str = "live",
    audit_tracks: list[dict] | None = None,
) -> tuple[list[Segment], dict]:
    """Re-check blur segments; return (kept_segments, stats).

    Fail-open: uncertain / Man / no face → drop blur.
    Anime style: reuse WD14 confirm when available; else gender model.
    """
    if not segments:
        return [], {"kept": 0, "dropped": 0, "reasons": {}}

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"cleanup: cannot open {src}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1

    # Group by uid — one decision for the whole track.
    by_uid: dict[int, list[Segment]] = defaultdict(list)
    for s in segments:
        by_uid[s.uid].append(s)

    thr = max(float(gender_threshold), CLEANUP_WOMAN_THR)
    clf = None
    anime_confirm = None
    if style == "anime":
        try:
            from anime_models import AnimeGenderClassifier, confirm_woman_wd14
            anime_confirm = confirm_woman_wd14
            clf = AnimeGenderClassifier(threshold=thr)
        except Exception:
            clf = GenderClassifier(thr)
    else:
        clf = GenderClassifier(thr)

    kept_uids: set[int] = set()
    drop_reasons: dict[str, int] = defaultdict(int)
    decisions: dict[int, str] = {}

    print("=" * 70)
    print("CLEANUP PASS: reconfirm Woman on blur segments (fail-open drop)")
    print(f"  tracks={len(by_uid)}  woman_thr={thr:.2f}  style={style}")
    print("=" * 70)

    cap.release()
    from common import iter_frames

    # 1) plan: one mid-frame sample per uid (geometry junk dropped up front)
    plan: dict[int, list[tuple[int, Box]]] = defaultdict(list)
    extra_plan: dict[int, list[tuple[int, Box]]] = defaultdict(list)
    for uid, segs in by_uid.items():
        # Sample mid of the longest segment for this uid.
        s = max(segs, key=lambda x: x.end - x.start)
        mid = (s.start + s.end) // 2
        box = _interp_box(s, mid)
        ok_geo, geo_note = _geometry_ok(box, W, H)
        if not ok_geo:
            drop_reasons[geo_note.split("=")[0].strip()] += 1
            decisions[uid] = f"cleanup drop ({geo_note})"
            continue
        plan[mid].append((uid, box))
        if style != "anime":
            # live: 4 more samples across the uid's whole span. One mid
            # frame dropped real women whose face was turned away right
            # there (the bride at 2:05, looking down at 128.6 s).
            f0 = min(x.start for x in segs)
            f1 = max(x.end for x in segs)
            for q in (0.1, 0.3, 0.7, 0.9):
                f = int(f0 + q * (f1 - f0))
                own = min(segs, key=lambda g: 0 if g.start <= f <= g.end
                          else min(abs(f - g.start), abs(f - g.end)))
                extra_plan[f].append((uid, _interp_box(own, f)))

    # 2) read every needed frame in ONE front-to-back pass; keep only crops
    crops: dict[int, np.ndarray] = {}
    extra_crops: dict[int, list] = defaultdict(list)
    for fidx, frame in iter_frames(src, set(plan.keys()) | set(extra_plan.keys())):
        for uid, box in plan.get(fidx, []):
            x, y, w, h = (int(v) for v in box)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            crops[uid] = frame[y0:y1, x0:x1].copy()
        for uid, box in extra_plan.get(fidx, []):
            x, y, w, h = (int(v) for v in box)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            c = frame[y0:y1, x0:x1]
            if c.size and c.shape[0] >= 32 and c.shape[1] >= 32:
                extra_crops[uid].append(c.copy())

    # 3) live: one batched gender pass over all crops (GPU when available)
    planned = [uid for items in plan.values() for uid, _b in items]
    live_res: dict[int, tuple] = {}
    extra_res: dict[int, list] = defaultdict(list)
    if not (style == "anime" and anime_confirm is not None) \
            and hasattr(clf, "classify_many"):
        ok_uids = [u for u in planned if u in crops
                   and crops[u].size and crops[u].shape[0] >= 32
                   and crops[u].shape[1] >= 32]
        for i in range(0, len(ok_uids), 32):
            chunk = ok_uids[i:i + 32]
            for u, r in zip(chunk, clf.classify_many([crops[u] for u in chunk])):
                live_res[u] = r
        flat = [(u, c) for u, cs in extra_crops.items() for c in cs]
        for i in range(0, len(flat), 32):
            ch = flat[i:i + 32]
            for (u, _c), r in zip(ch, clf.classify_many([c for _u, c in ch])):
                extra_res[u].append(r)

    for uid in planned:
        crop = crops.get(uid)
        if crop is None:
            drop_reasons["no frame"] += 1
            decisions[uid] = "cleanup drop (no frame)"
            continue
        if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
            drop_reasons["bad crop"] += 1
            decisions[uid] = "cleanup drop (bad crop)"
            continue

        keep = False
        note = ""
        if style == "anime" and anime_confirm is not None:
            from video_blur import (
                ANIME_MIN_FITNA, ANIME_REQUIRE_FITNA, ANIME_WD14_GIRL_MARGIN,
                ANIME_WD14_MIN_GIRL,
            )
            ok_w, pg, pb, note = anime_confirm(
                crop,
                min_girl=ANIME_WD14_MIN_GIRL,
                margin=ANIME_WD14_GIRL_MARGIN,
                min_side=48,
                require_fitna=ANIME_REQUIRE_FITNA,
                min_fitna=ANIME_MIN_FITNA,
            )
            keep = bool(ok_w)
            if not keep:
                note = note or "anime wd14 reject"
        else:
            label, conf = (live_res[uid] if uid in live_res
                           else clf.classify(crop))
            samples = [(label, conf)] + extra_res.get(uid, [])
            men = [c for lab, c in samples if lab == "Man"]
            women = [c for lab, c in samples if lab == "Woman" and c >= thr]
            # Keep a track whose samples show the woman at least as often as
            # a man. Men are removed at the RIGHT moments afterwards by the
            # man guard (every 0.5 s, face + body), instead of dropping the
            # whole track for one late sample where the box had drifted onto
            # a man (that dropped the bride at 2:05 entirely).
            if women and len(women) >= len(men):
                keep = True
                note = (f"Woman P={max(women):.2f} ({len(women)}/{len(samples)} "
                        f"samples, {len(men)} man -> man guard trims)")
            elif men:
                note = f"Man P={max(men):.2f} ({len(samples)} samples)"
            else:
                note = f"uncertain P={conf:.2f} ({len(samples)} samples)"

        if keep:
            kept_uids.add(uid)
            decisions[uid] = f"cleanup keep ({note})"
        else:
            key = note.split()[0] if note else "reject"
            drop_reasons[key] += 1
            decisions[uid] = f"cleanup drop ({note})"

    kept =[s for s in segments if s.uid in kept_uids]
    stats = {
        "input_segments": len(segments),
        "input_uids": len(by_uid),
        "kept_segments": len(kept),
        "kept_uids": len(kept_uids),
        "dropped_uids": len(by_uid) - len(kept_uids),
        "reasons": dict(drop_reasons),
        "decisions": {str(k): v for k, v in decisions.items()},
    }
    print(f"Cleanup: kept {stats['kept_uids']}/{stats['input_uids']} tracks "
          f"({stats['kept_segments']} segments); "
          f"dropped {stats['dropped_uids']} → {dict(drop_reasons)}")

    # Patch audit track decisions when provided.
    if audit_tracks is not None:
        for t in audit_tracks:
            uid = t.get("track_id")
            if uid in decisions:
                prev = str(t.get("decision", ""))
                if uid in kept_uids:
                    if prev.startswith("blur"):
                        t["decision"] = f"{prev}; {decisions[uid]}"
                    else:
                        t["decision"] = decisions[uid]
                else:
                    t["decision"] = decisions[uid]

    return kept, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Cleanup false-positive blur segments")
    ap.add_argument("--input", required=True, help="source video")
    ap.add_argument("--audit", required=True, help="audit JSON with tracks")
    ap.add_argument("--segments", default=None,
                    help="optional segments JSON (list of {uid,start,end,box0,box1})")
    ap.add_argument("--gender-threshold", type=float, default=0.80)
    ap.add_argument("--style", choices=["live", "anime"], default="live")
    ap.add_argument("--out-audit", default=None)
    args = ap.parse_args()

    doc = json.loads(Path(args.audit).read_text(encoding="utf-8"))
    style = args.style or (doc.get("policy") or {}).get("style") or "live"

    segments: list[Segment] = []
    if args.segments and Path(args.segments).is_file():
        raw = json.loads(Path(args.segments).read_text(encoding="utf-8"))
        for r in raw:
            segments.append(Segment(
                int(r["uid"]), int(r["start"]), int(r["end"]),
                tuple(r["box0"]), tuple(r["box1"]), float(r.get("conf", 1.0))))
    else:
        # Rebuild crude 1-frame segments from audit blur tracks (no boxes → skip)
        print("No --segments file; cleanup needs boxes. Pass segments from "
              "video_blur (pipeline does this automatically).")
        return 1

    kept, stats = cleanup_segments(
        Path(args.input), segments,
        gender_threshold=args.gender_threshold,
        style=style,
        audit_tracks=doc.get("tracks"),
    )
    doc["cleanup"] = {k: v for k, v in stats.items() if k != "decisions"}
    doc["cleanup"]["decisions_sample"] = dict(list(stats["decisions"].items())[:50])
    out = Path(args.out_audit) if args.out_audit else Path(args.audit)
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"Wrote {out} | kept segments={len(kept)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
