"""Video stage: detect people -> classify gender (women only) -> blur -> encode.

BLUR POLICY (fail-open, women-only) — men must NEVER be blurred:
  * A person is blurred ONLY if their track's gender votes form a confident
    Woman majority:  woman_votes >= MIN_VOTES (3)  AND
    woman_votes / confident_votes >= WOMAN_MAJORITY (0.60).
  * A "vote" is one YOLO detection + one deepface gender classification on
    the face crop. Votes below --gender-threshold (default 0.80 woman
    probability) count as "uncertain" and are excluded from the majority.
  * ANY classifier error, missing model, or unusable face crop => vote
    "uncertain" => the track is NOT blurred. Uncertainty can only cause a
    missed blur (woman not blurred), never a wrongful blur of a man.
  * Debug-only overrides: --gender-mode all (blur every person) and
    --gender-mode none (blur nobody). The production default is "auto" =
    the women-only voting policy above.

Two-pass design (memory-friendly for full movies):
  Pass 1: decode; every --detect-every frames run YOLO person detection;
     classify each person crop; track persons by nearest-center matching
     with persistent ids; emit per-track segments (start, end, box0, box1).
     At track close, finalize the voting decision and write an audit record.
  Pass 2: decode again; interpolate boxes linearly inside decided segments;
     blur (strong Gaussian or pixel mosaic) + 10% padding; pipe raw frames
     to ffmpeg stdin.

Encoder: hevc_qsv (Intel Quick Sync) when available, else libx265. For
maximum quality use --encoder x265 --crf 18 --preset slow.

An audit JSON (default: <output>.audit.json) lists every track: frames
seen, votes, confidence stats, and the final blur decision.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from common import MODELS_DIR, ffmpeg, probe

# --- policy constants (printed in the startup banner) -----------------------
MIN_VOTES = 3          # confident votes needed before a track can be blurred
WOMAN_MAJORITY = 0.60  # share of confident votes that must be Woman

# Tightened ANIME-only policy (--style anime): feminine male (bishounen)
# characters score high P(Woman), and anime's short cuts let small vote
# bars clear too fast. Every bar below is a MEN-PROTECTION measure.
ANIME_MIN_VOTES = 5          # confident Woman votes required (was 3)
ANIME_MIN_MEAN_PWOMAN = 0.90 # mean P(Woman) across Woman votes must beat this
ANIME_MAN_VETO_CONF = 0.90   # ONE Man vote at P>=this vetoes the whole track
ANIME_MIN_DETS = 2           # track must span >= 2 distinct detection frames

POLICY_BANNER_TMPL = """
======================================================================
HALAL CUT - BLUR POLICY: WOMEN ONLY (fail-open)
  * blur a track ONLY if  woman_votes >= {min_votes}  AND
    woman_votes / confident_votes >= {majority:.0%}
  * classifier errors / low confidence / missing model => NO blur
  * MEN MUST NEVER BE BLURRED - uncertainty always resolves to SKIP
  * debug only: --gender-mode all | none (defaults: auto = policy above)
----------------------------------------------------------------------
style = ANIME - tightened bars (all men-protection measures):
  * >= {a_min_votes} confident Woman votes
  * mean P(Woman) across Woman votes >= {a_mean}
  * HARD VETO: any single Man vote with P >= {a_veto} skips the track
  * track must span >= {a_dets} distinct detection frames
======================================================================"""

POLICY_BANNER = f"""
======================================================================
HALAL CUT - BLUR POLICY: WOMEN ONLY (fail-open)
  * blur a track ONLY if  woman_votes >= {MIN_VOTES}  AND
    woman_votes / confident_votes >= {WOMAN_MAJORITY:.0%}
  * classifier errors / low confidence / missing model => NO blur
  * MEN MUST NEVER BE BLURRED - uncertainty always resolves to SKIP
  * debug only: --gender-mode all | none (defaults: auto = policy above)
======================================================================"""


# --------------------------------------------------------------------------- boxes

Box = tuple[float, float, float, float]  # x, y, w, h


def pad_box(box: Box, pad: float, W: int, H: int) -> Box:
    x, y, w, h = box
    px, py = w * pad, h * pad
    x0 = max(0.0, x - px)
    y0 = max(0.0, y - py)
    x1 = min(float(W), x + w + px)
    y1 = min(float(H), y + h + py)
    return (x0, y0, x1 - x0, y1 - y0)


def center(box: Box) -> tuple[float, float]:
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def blur_region(frame: np.ndarray, box: Box, strength: int, mode: str) -> None:
    """In-place strong blur / pixelate over a box."""
    H, W = frame.shape[:2]
    x0 = max(0, int(round(box[0])))
    y0 = max(0, int(round(box[1])))
    x1 = min(W, int(round(box[0] + box[2])))
    y1 = min(H, int(round(box[1] + box[3])))
    bw, bh = x1 - x0, y1 - y0
    if bw < 4 or bh < 4:
        return
    roi = frame[y0:y1, x0:x1]
    if mode == "pixel":
        k = max(2, strength // 12)
        small = cv2.resize(roi, (max(1, bw // k), max(1, bh // k)),
                           interpolation=cv2.INTER_LINEAR)
        frame[y0:y1, x0:x1] = cv2.resize(small, (bw, bh),
                                         interpolation=cv2.INTER_NEAREST)
    else:
        k = max(3, strength | 1)
        blurred = cv2.GaussianBlur(roi, (k, k), 0)
        blurred = cv2.GaussianBlur(blurred, (k, k), 0)  # double pass = stronger
        frame[y0:y1, x0:x1] = blurred


# --------------------------------------------------------------------------- encoder

def qsv_supported(ffmpeg_bin: Path) -> bool:
    try:
        p = subprocess.run(
            [str(ffmpeg_bin), "-v", "error", "-f", "lavfi", "-i",
             "testsrc2=duration=0.2:size=256x256:rate=10",
             "-c:v", "hevc_qsv", "-f", "null", "-"],
            capture_output=True, timeout=60,
        )
        return p.returncode == 0
    except Exception:
        return False


def encoder_args(ffmpeg_bin: Path, mode: str = "auto", crf: int = 26,
                 preset: str = "veryfast") -> list[str]:
    if mode != "x265" and qsv_supported(ffmpeg_bin):
        print(f"Encoder: hevc_qsv (Intel Quick Sync)")
        return ["-c:v", "hevc_qsv", "-preset", "medium", "-global_quality", str(crf)]
    print(f"Encoder: libx265 preset={preset} crf={crf} (CPU)")
    return ["-c:v", "libx265", "-preset", preset, "-crf", str(crf),
            "-x265-params", "log-level=error"]


# --------------------------------------------------------------------------- models

class PersonDetector:
    """Ultralytics YOLO person detector on CPU."""

    def __init__(self, weights: str = "yolo11n.pt", conf: float = 0.35, imgsz: int = 480):
        from ultralytics import YOLO
        self.conf = conf
        self.imgsz = imgsz
        target = MODELS_DIR / weights
        if target.is_file():
            self.model = YOLO(str(target))
        else:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            try:
                self.model = YOLO(str(target))  # auto-downloads to path
                print(f"YOLO weights cached at {target}")
            except Exception:
                print("Could not pre-place weights in models/, using default download")
                self.model = YOLO(weights)

    def detect(self, frame: np.ndarray) -> list[tuple[Box, float]]:
        res = self.model.predict(
            frame, classes=[0], conf=self.conf, imgsz=self.imgsz,
            device="cpu", verbose=False,
        )
        out: list[tuple[Box, float]] = []
        for b in res[0].boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append(((x1, y1, x2 - x1, y2 - y1), float(b.conf[0])))
        return out


class GenderClassifier:
    """deepface Gender model on face crops. FAIL-OPEN: any problem => None.

    Returns (label, confidence) where label is "Woman", "Man", or None
    (None = uncertain; the caller treats None as a SKIP vote).
    """

    def __init__(self, threshold: float = 0.80):
        self.threshold = threshold   # min P(Woman) to vote "Woman"; else Man/uncertain
        self._deepface = None
        self.failed = False
        self.count = 0
        self.errors = 0

    def _lazy(self):
        if self._deepface is None and not self.failed:
            try:
                from deepface import DeepFace  # weights download on first call
                self._deepface = DeepFace
                print("deepface gender model loaded")
            except Exception as e:
                self.failed = True
                print(f"deepface unavailable ({type(e).__name__}: {e})")
                print("-> FAIL-OPEN: gender unknown, NO ONE will be blurred")
        return self._deepface

    def classify(self, crop_bgr: np.ndarray) -> tuple[str | None, float]:
        """Classify a person-box crop. Returns ("Woman"|"Man"|None, conf 0..1)."""
        self.count += 1
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 32 or crop_bgr.shape[1] < 32:
            self.errors += 1
            return None, 0.0
        m = self._lazy()
        if m is None:
            self.errors += 1
            return None, 0.0
        try:
            # deepface >=0.0.90: Gender model via analyze(), not represent().
            # NOTE: deepface expects numpy arrays in BGR (OpenCV order) -
            # pass the crop as-is, do NOT convert to RGB.
            # Strategy: hand deepface the FULL person-box crop and let its
            # own detector find + align the face. Do NOT pre-crop to the
            # "face region" - that cuts off chins and breaks the detector.
            res = None
            try:
                res = m.analyze(
                    img_path=crop_bgr,
                    actions=["gender"],
                    detector_backend="opencv",
                    enforce_detection=True,
                    silent=True,
                )
            except Exception:
                res = None
            if not res:
                # fallback: whole crop as-is (skip detection)
                res = m.analyze(
                    img_path=crop_bgr,
                    actions=["gender"],
                    detector_backend="skip",
                    enforce_detection=False,
                    silent=True,
                )
            if isinstance(res, dict):
                res = [res]
            if not res:
                self.errors += 1
                return None, 0.0
            r0 = res[0]
            scores = r0.get("gender") or {}
            dom = r0.get("dominant_gender")
            if dom is None or not scores:
                self.errors += 1
                return None, 0.0
            conf = float(scores.get(dom, 0.0))
            # deepface returns percentages (0..100) - normalize to 0..1
            if conf > 1.0:
                conf /= 100.0
            if dom == "Woman" and conf < self.threshold:
                # not confident enough to call it Woman -> uncertain, not Man
                # (avoid wrongful Man votes on borderline crops)
                return None, conf
            return dom, conf
        except Exception:
            self.errors += 1
            return None, 0.0

    def person_crop(self, frame_bgr: np.ndarray, box: Box) -> np.ndarray:
        """Full person-box crop (clamped to frame). deepface's own detector
        locates and aligns the face inside this crop."""
        H, W = frame_bgr.shape[:2]
        x, y, w, h = box
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(W, int(x + w))
        y1 = min(H, int(y + h))
        return frame_bgr[y0:y1, x0:x1]

    def face_crop(self, frame_bgr: np.ndarray, box: Box) -> np.ndarray:
        """Face-ish crop: upper 45% of the person box, middle 60% width.
        Used only as a fallback classifier input."""
        H, W = frame_bgr.shape[:2]
        x, y, w, h = box
        fh = max(48, int(0.45 * h))
        fw = max(48, int(0.60 * w))
        cx = int(x + w / 2)
        x0 = max(0, min(W - fw, cx - fw // 2))
        y0 = max(0, min(H - 48, int(y)))
        return frame_bgr[y0:min(H, y0 + fh), x0:min(W, x0 + fw)]


# --------------------------------------------------------------------------- tracking

@dataclass
class Segment:
    uid: int
    start: int          # frame index (inclusive)
    end: int            # frame index (inclusive)
    box0: Box
    box1: Box
    conf: float


@dataclass
class TrackAudit:
    uid: int
    detections: int = 0
    votes: Counter = field(default_factory=Counter)
    conf_sum: float = 0.0
    conf_max: float = 0.0
    decision: str = "open"
    first_frame: int | None = None
    last_frame: int | None = None
    confs_woman: list = field(default_factory=list)   # P(Woman) per Woman vote
    confs_man: list = field(default_factory=list)     # P(Male) per Man vote
    det_frames: list = field(default_factory=list)    # distinct detection frames

    def add_vote(self, label: str | None, conf: float, frame_idx: int) -> None:
        self.detections += 1
        self.votes[label or "uncertain"] += 1
        self.conf_sum += conf
        self.conf_max = max(self.conf_max, conf)
        if label == "Woman":
            self.confs_woman.append(conf)
        elif label == "Man":
            self.confs_man.append(conf)
        if frame_idx not in self.det_frames:
            self.det_frames.append(frame_idx)
        if self.first_frame is None:
            self.first_frame = frame_idx
        self.last_frame = frame_idx

    def finalize(self, gender_mode: str, threshold: float,
                 style: str = "live") -> str:
        if gender_mode == "all":
            self.decision = "blur (debug: gender-mode all)"
            return "blur"
        if gender_mode == "none":
            self.decision = "skip (debug: gender-mode none)"
            return "skip"
        w = self.votes.get("Woman", 0)
        m = self.votes.get("Man", 0)
        confident = w + m
        conf_mean = (self.conf_sum / self.detections) if self.detections else 0.0
        if style == "anime":
            # TIGHTENED ANIME POLICY (bishounen/feminine males get high
            # P(Woman); short anime cuts clear small vote bars too fast):
            #  * >= 5 confident votes
            #  * mean P(Woman) across votes >= 0.90
            #  * HARD VETO: any single Man vote with P >= 0.90 kills the track
            #  * track must span >= 2 distinct detection frames
            man_peak = max(self.confs_man) if self.confs_man else 0.0
            woman_mean = (sum(self.confs_woman) / w) if w else 0.0
            if m and man_peak >= ANIME_MAN_VETO_CONF:
                self.decision = (f"skip (MAN VETO: Man vote P={man_peak:.2f} "
                                 f">= {ANIME_MAN_VETO_CONF})")
                return "skip"
            if len(self.det_frames) < ANIME_MIN_DETS:
                self.decision = (f"skip (span {len(self.det_frames)} det-frames "
                                 f"< {ANIME_MIN_DETS})")
                return "skip"
            if w >= ANIME_MIN_VOTES and woman_mean >= ANIME_MIN_MEAN_PWOMAN:
                self.decision = (f"blur (anime: Woman {w}x mean P={woman_mean:.2f} "
                                 f">= {ANIME_MIN_MEAN_PWOMAN}, no man veto, "
                                 f"{len(self.det_frames)} det-frames)")
                return "blur"
            if w < ANIME_MIN_VOTES:
                self.decision = (f"skip (only {w} Woman votes < {ANIME_MIN_VOTES})")
            else:
                self.decision = (f"skip (mean P(Woman) {woman_mean:.2f} "
                                 f"< {ANIME_MIN_MEAN_PWOMAN})")
            return "skip"
        # live-action policy (unchanged)
        if w >= MIN_VOTES and confident and w / confident >= WOMAN_MAJORITY:
            self.decision = (f"blur (woman majority {w}/{confident} "
                             f">= {WOMAN_MAJORITY:.0%}, min {MIN_VOTES} votes)")
            return "blur"
        if confident < MIN_VOTES:
            self.decision = f"skip (only {confident} confident votes < {MIN_VOTES})"
        else:
            self.decision = f"skip (woman share {w}/{confident} < {WOMAN_MAJORITY:.0%})"
        return "skip"


def match_tracks(
    prev: list[tuple[Box, int]],
    cur_boxes: list[Box],
) -> list[int]:
    """Greedy nearest-center matching; returns cur-index -> prev-index (-1 new).
    prev entries are (box, prev_index_in_prev_list)."""
    pairs: list[tuple[float, int, int]] = []
    for i, (pb, _) in enumerate(prev):
        pc = center(pb)
        for j, cb in enumerate(cur_boxes):
            cc = center(cb)
            d = ((pc[0] - cc[0]) ** 2 + (pc[1] - cc[1]) ** 2) ** 0.5
            scale = (pb[2] + pb[3] + cb[2] + cb[3]) / 4.0
            if d <= max(40.0, scale):
                pairs.append((d, i, j))
    pairs.sort()
    pi: set[int] = set()
    cj: set[int] = set()
    out = [-1] * len(cur_boxes)
    for _, i, j in pairs:
        if i in pi or j in cj:
            continue
        pi.add(i)
        cj.add(j)
        out[j] = i
    return out


def postprocess_matches(
    mapping: list[int],
    prev_boxes: list[Box],
    cur_boxes: list[Box],
    prev_img: np.ndarray | None,
    cur_img: np.ndarray | None,
) -> list[int]:
    """Scene-cut hard reset: on a hard cut (frame-level appearance change)
    or a suspiciously large per-track jump, drop ALL matches and start
    fresh tracks. Without this, nearest-center matching can chain different
    people across a cut and pool one person's votes onto another."""
    if prev_img is None or cur_img is None:
        return mapping
    # mean absolute pixel difference of 64x64 gray thumbnails (0..255 scale).
    # Consecutive frames of one shot: small (<8). Hard cut: large.
    # NOTE: convert to float FIRST - uint8 subtraction wraps around.
    try:
        pdiff = float(np.mean(np.abs(
            prev_img.astype(np.float32) - cur_img.astype(np.float32))))
    except Exception:
        pdiff = 0.0
    hard_cut = pdiff > 20.0

    jumps = False
    for j, m in enumerate(mapping):
        if m < 0:
            continue
        pb, cb = prev_boxes[m], cur_boxes[j]
        pc, cc = center(pb), center(cb)
        if pb[2] * pb[3] < 1.0:
            jumps = True
            break
        dist = ((pc[0] - cc[0]) ** 2 + (pc[1] - cc[1]) ** 2) ** 0.5
        if dist > max(pb[2], pb[3], cb[2], cb[3]) * 1.5:
            jumps = True
            break
    if hard_cut or jumps:
        return [-1] * len(mapping)
    return mapping


# --------------------------------------------------------------------------- pass 1

def extract_face_or_person(classifier, frame: np.ndarray, box: Box, style: str) -> np.ndarray:
    """Classifier input crop: face/head box for anime models (they are
    trained on head crops), full person box for live-action deepface."""
    if style == "anime":
        return classifier.head_crop(frame, box)
    return classifier.person_crop(frame, box)


def detect_pass(cap, total: int, fps: float, args, audit_out: Path):
    """Pass 1: detect + classify + track + emit segments for decided tracks."""
    if args.style == "anime":
        from anime_models import AnimeFaceDetector, AnimeGenderClassifier
        detector = AnimeFaceDetector(conf=args.conf, imgsz=args.imgsz)
        classifier = AnimeGenderClassifier(threshold=args.gender_threshold)
    else:
        detector = PersonDetector(args.yolo_weights, args.conf, args.imgsz)
        classifier = GenderClassifier(args.gender_threshold)

    if args.style == "anime":
        print(POLICY_BANNER_TMPL.format(
            min_votes=MIN_VOTES, majority=WOMAN_MAJORITY,
            a_min_votes=ANIME_MIN_VOTES, a_mean=ANIME_MIN_MEAN_PWOMAN,
            a_veto=ANIME_MAN_VETO_CONF, a_dets=ANIME_MIN_DETS))
    else:
        print(POLICY_BANNER)
    print(f"style: {args.style} | "
          f"gender threshold (min P(Woman) to vote Woman): {args.gender_threshold}")

    # current (open) tracks, parallel lists
    t_uid: list[int] = []
    t_box: list[Box] = []
    t_det: list[int] = []          # frame of last detection
    t_conf: list[float] = []
    next_uid = 0
    audits: dict[int, TrackAudit] = {}
    segments: list[Segment] = []
    prev_boxes: list[Box] = []
    vinfo = probe(str(args.input))
    vs = next(s for s in vinfo["streams"] if s["codec_type"] == "video")
    W, H = int(vs["width"]), int(vs["height"])

    hold = args.detect_every * 3 + 15   # frames to keep a lost track's blur alive

    def close_track(pos: int, end_frame: int) -> None:
        uid = t_uid[pos]
        a = audits[uid]
        a.finalize(args.gender_mode, args.gender_threshold, args.style)
        # extend visibility to last detection + hold
        end = max(a.last_frame or t_det[pos], t_det[pos]) + hold
        box = t_box[pos]
        if args.style == "anime":
            # faces are small relative to anime characters: expand the box
            # downward to cover head+torso (configurable)
            box = AnimeGenderClassifier.face_to_character_box(
                box, W, H,
                width_scale=args.anime_body_width_scale,
                height_scale=args.anime_body_height_scale)
        segments.append(Segment(uid, t_det[pos], end, box, box, t_conf[pos]))

    pbar = tqdm(total=total or None, unit="f", desc="detect")
    idx = 0
    limit = int((args.max_seconds or 10 ** 9) * fps)
    prev_thumb: np.ndarray | None = None
    while True:
        ok, frame = cap.read()
        if not ok or idx >= limit:
            break
        if idx % args.detect_every == 0:
            # 64x64 gray thumbnail for scene-cut detection (pixel diff)
            thumb = cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2GRAY)
            dets = detector.detect(frame)
            boxes = [b for b, _ in dets]
            mapping = match_tracks([(b, i) for i, b in enumerate(prev_boxes)],
                                   boxes) if (prev_boxes and boxes) \
                else [-1] * len(boxes)
            mapping = postprocess_matches(mapping, prev_boxes, boxes,
                                          prev_thumb, thumb)
            prev_thumb = thumb

            matched_prev = {m for m in mapping if m >= 0}

            # close tracks not matched this round
            n_uid, n_box, n_det, n_conf = [], [], [], []
            for pi_pos in range(len(t_uid)):
                if pi_pos in matched_prev:
                    continue
                close_track(pi_pos, idx)

            # open/update tracks; classify each detection once
            for j, m in enumerate(mapping):
                box, conf = dets[j]
                vote_crop = extract_face_or_person(classifier, frame, box, args.style)
                if m >= 0 and m in matched_prev:
                    uid = t_uid[m]
                    audits[uid].add_vote(*classifier.classify(vote_crop), idx)
                    # close the previous piece (last det -> now)
                    segments.append(Segment(uid, t_det[m], idx, t_box[m], box, conf))
                else:
                    uid = next_uid
                    next_uid += 1
                    audits[uid] = TrackAudit(uid=uid, first_frame=idx, last_frame=idx)
                    audits[uid].add_vote(*classifier.classify(vote_crop), idx)
                n_uid.append(uid)
                n_box.append(box)
                n_det.append(idx)
                n_conf.append(conf)

            t_uid, t_box, t_det, t_conf = n_uid, n_box, n_det, n_conf
            prev_boxes = boxes
        idx += 1
        pbar.update(1)
    pbar.close()

    # close remaining open tracks
    for pi_pos in range(len(t_uid)):
        close_track(pi_pos, idx)

    # keep only segments of tracks decided "blur"
    blurred_uids = {uid for uid, a in audits.items() if a.decision.startswith("blur")}
    kept = [s for s in segments if s.uid in blurred_uids]
    kept.sort(key=lambda s: s.start)

    # merge overlapping/adjacent pieces of the same uid to keep pass 2 simple
    merged: list[Segment] = []
    for s in kept:
        if merged and merged[-1].uid == s.uid and s.start <= merged[-1].end:
            last = merged[-1]
            merged[-1] = Segment(last.uid, last.start, max(last.end, s.end),
                                 last.box0, s.box1, max(last.conf, s.conf))
        else:
            merged.append(s)

    # write audit JSON
    anime_policy = {
        "min_woman_votes": ANIME_MIN_VOTES,
        "min_mean_p_woman": ANIME_MIN_MEAN_PWOMAN,
        "man_veto_conf": ANIME_MAN_VETO_CONF,
        "min_det_frames": ANIME_MIN_DETS,
        "rationale": "bishounen protection: feminine males score high "
                     "P(Woman); every bar exists to prevent male blurs",
    } if args.style == "anime" else None
    audit_doc = {
        "policy": {
            "mode": args.gender_mode,
            "style": args.style,
            "woman_majority": WOMAN_MAJORITY,
            "min_votes": MIN_VOTES,
            "gender_threshold": args.gender_threshold,
            "fail_open": True,
            "anime": anime_policy,
        },
        "classifier_calls": classifier.count,
        "classifier_errors": classifier.errors,
        "tracks": [],
    }
    for uid in sorted(audits):
        a = audits[uid]
        w, m = a.votes.get("Woman", 0), a.votes.get("Man", 0)
        audit_doc["tracks"].append({
            "track_id": uid,
            "frames_seen": a.detections,
            "first_frame": a.first_frame,
            "last_frame": a.last_frame,
            "votes": {"Woman": w, "Man": m, "uncertain": a.votes.get("uncertain", 0)},
            "conf_mean": round(a.conf_sum / a.detections, 3) if a.detections else 0.0,
            "conf_max": round(a.conf_max, 3),
            "conf_per_vote": {
                "woman": [round(c, 3) for c in a.confs_woman],
                "man": [round(c, 3) for c in a.confs_man],
            },
            "det_frames_count": len(a.det_frames),
            "decision": a.decision,
        })
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_out, "w", encoding="utf-8") as f:
        json.dump(audit_doc, f, indent=2)

    n_blur = sum(1 for t in audit_doc["tracks"] if t["decision"].startswith("blur"))
    print(f"Tracks: {len(audits)} | blurred: {n_blur} | skipped: {len(audits) - n_blur}")
    print(f"Audit JSON: {audit_out}")
    return merged


# --------------------------------------------------------------------------- pass 2

def blur_pass(src: Path, dst: Path, segments: list[Segment], args,
              W: int, H: int, fps: float, total: int) -> int:
    by_frame: dict[int, list[Segment]] = {}
    for s in segments:
        by_frame.setdefault(s.start, []).append(s)

    running: list[Segment] = []
    enc = encoder_args(ffmpeg(), args.encoder, args.crf, args.preset)
    cmd = [str(ffmpeg()), "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-",
           "-an", "-sn", "-dn", *enc, str(dst)]
    print("+ " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    cap = cv2.VideoCapture(str(src))
    limit = int((args.max_seconds or 10 ** 9) * fps)
    n_blur = 0
    pbar = tqdm(total=min(total, limit) if total else None, unit="f", desc="blur")
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or idx >= limit:
            break
        for s in by_frame.get(idx, ()):
            running.append(s)
        running = [s for s in running if s.end >= idx]
        for s in running:
            t = 0.0 if s.end == s.start else (idx - s.start) / (s.end - s.start)
            t = min(1.0, max(0.0, t))
            box = tuple(np.interp(t, [0, 1], [s.box0[i], s.box1[i]]) for i in range(4))
            box = pad_box(box, args.pad, W, H)
            blur_region(frame, box, args.blur_strength, args.blur_mode)
            n_blur += 1
        proc.stdin.write(frame.tobytes())
        idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg encoder exited {ret}")
    return n_blur


# --------------------------------------------------------------------------- main

def parse_fps(r: str) -> float:
    try:
        fr = Fraction(r)
        return float(fr.numerator) / float(fr.denominator)
    except Exception:
        return 25.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Halal Cut video blur stage")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audit-json", default=None,
                    help="path for the per-track audit JSON (default <output>.audit.json)")
    ap.add_argument("--detect-every", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--blur-strength", type=int, default=41)
    ap.add_argument("--blur-mode", choices=["gauss", "pixel"], default="gauss")
    ap.add_argument("--pad", type=float, default=0.10)
    ap.add_argument("--gender-mode", choices=["auto", "all", "none"], default="auto",
                    help="auto = women-only voting policy (default); all/none = debug")
    ap.add_argument("--gender-threshold", type=float, default=0.80,
                    help="min P(Woman) for a confident Woman vote (default 0.80)")
    ap.add_argument("--style", choices=["live", "anime"], default="live",
                    help="live = YOLO person + deepface; anime = anime face "
                         "detector + anime gender model")
    ap.add_argument("--anime-body-width-scale", type=float, default=1.9,
                    help="anime: blur box width = face width * this")
    ap.add_argument("--anime-body-height-scale", type=float, default=3.4,
                    help="anime: blur box height = face height * this (extends down)")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--yolo-weights", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--encoder", choices=["auto", "x265"], default="auto",
                    help="auto = hevc_qsv if available; x265 = force libx265")
    ap.add_argument("--crf", type=int, default=26, help="encoder quality (x265 CRF / qsv global_quality)")
    ap.add_argument("--preset", default="veryfast", help="libx265 preset when x265 is used")
    args = ap.parse_args()

    src, dst = Path(args.input), Path(args.output)
    dst.parent.mkdir(parents=True, exist_ok=True)
    audit_out = Path(args.audit_json) if args.audit_json else dst.with_suffix(".audit.json")

    info = probe(src)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    W, H = int(v["width"]), int(v["height"])
    fps = parse_fps(v.get("r_frame_rate", "25/1"))
    dur = float(info.get("format", {}).get("duration", 0) or 0)
    total = int(dur * fps) if dur else 0
    print(f"Input: {W}x{H} @ {fps:.3f} fps ({dur:.0f}s)")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open input")

    print("Pass 1/2: person detection + gender voting")
    import time
    t0 = time.time()
    segments = detect_pass(cap, total, fps, args, audit_out)
    t1 = time.time()
    cap.release()
    print(f"Decided blur segments: {len(segments)} (detect pass: {t1 - t0:.0f}s)")

    if segments or args.gender_mode != "none":
        print("Pass 2/2: blur + encode")
        n = blur_pass(src, dst, segments, args, W, H, fps, total)
        print(f"Person-frame blurs applied: {n}")
    else:
        print("No blur segments -> straight re-encode")
        blur_pass(src, dst, [], args, W, H, fps, total)
    print(f"Wrote {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
