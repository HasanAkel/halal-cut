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
import os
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
from scene_cuts import scene_bounds

# --- policy constants (printed in the startup banner) -----------------------
MIN_VOTES = 5          # confident votes needed before a track can be blurred
WOMAN_MAJORITY = 0.80  # share of confident votes that must be Woman

# Tightened ANIME-only policy (--style anime): feminine male (bishounen)
# characters score high P(Woman), and anime's short cuts let small vote
# bars clear too fast. Every bar below is a MEN-PROTECTION measure.
ANIME_MIN_VOTES = 5          # confident Woman votes required (was 3)
ANIME_MIN_MEAN_PWOMAN = 0.90 # mean P(Woman) across Woman votes must beat this
ANIME_MAN_VETO_CONF = 0.90   # ONE Man vote at P>=this vetoes the whole track
ANIME_MIN_DETS = 2           # track must span >= 2 distinct detection frames

# --- blur UX (smooth ramp / stability / hysteresis / focus mode) ------------
BLUR_RAMP_SEC = 0.35         # fade blur in/out over ~0.35s (no hard on/off)
BLUR_EMA_ALPHA = 0.40        # box smoothing between samples (1=raw boxes)
BLUR_HOLD_SEC = 1.00         # hysteresis: keep blur after a track disappears
# (was 0.50; user round 3: blur kept flickering on/off between sparse
# samples on spinning dancers — 1.0s hold fuses pieces into steady cover;
# scene-clamped in blur_pass so it can never cross a cut)
DEFAULT_BLUR_STRENGTH = 71   # gauss kernel (odd); pixel mode: strength//12
FOCUS_MIN_UIDS = int(os.environ.get("HALAL_FOCUS_MIN_UIDS", "6"))
FOCUS_WINDOW_SEC = 3.0       # crowd window length for focus-mode detection
# Final WD14 1girl/1boy confirmation (dvgg alone mislabels sports-anime males)
ANIME_WD14_MIN_GIRL = 0.85
ANIME_WD14_GIRL_MARGIN = 0.20
ANIME_WD14_MIN_SIDE = 72   # reject tiny crowd faces (WD14 hallucinates 1girl)
ANIME_WD14_MIN_CROPS = 2   # single lucky crop must not unlock a blur
# Fitna-only: ordinary girls / sports cast skipped; need strong curve tags
ANIME_REQUIRE_FITNA = True
ANIME_MIN_FITNA = 1.15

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
  * FINAL GATE: WD14 1girl must beat 1boy (mislabels from dvgg alone blocked)
  * FITNA ONLY: blur only if curve/sexualization score clears the bar
    (large_breasts/cleavage/wide_hips/...); ordinary girls & men skipped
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


BLUR_MAX_CELLS = 20     # blurred region keeps <= ~20 cells across its short side


def _blur_factor(strength: int, bw: int, bh: int) -> int:
    """Downscale factor for the strong blur, SCALED TO THE PERSON: the
    blurred region is reduced to <= BLUR_MAX_CELLS cells across its short
    side whatever its size. A fixed /5 (strength 71) left eyes and mouth
    readable on 1080p close-ups (Godfather 20 s, ~250 px face)."""
    return max(2, strength // 12, int(min(bw, bh) / BLUR_MAX_CELLS))


def _box_kernel(strength: int, bw: int, bh: int) -> int:
    """Grain-matched box blur kernel, also scaled to the region size."""
    return max(3, (strength // 2) | 1, (int(min(bw, bh) / 12)) | 1)


def blur_region(frame: np.ndarray, box: Box, strength: int, mode: str,
                alpha: float = 1.0, mask: np.ndarray | None = None,
                feather: int = 9) -> None:
    """In-place strong blur / pixelate over a box, with alpha ramp support.

    Gauss mode double-pass + a box-blur max() mix so film grain survives
    (plain gaussian on grain leaves visible sharp-edges banding around the
    blurred region; mixing back a noisier box blur hides the boundary).
    alpha < 1 blends the effect with the original ROI (fade in/out).

    mask (optional): uint8 255/0 person-shape mask in FULL-FRAME coordinates.
    When given, the blur is composited ONLY where the mask is set (feathered
    edges), so a neighboring man right beside the blurred woman stays
    visually clean — the user-visible fix for "the square blurs the man
    next to her". The rectangle is still processed (so the effect matches
    the no-mask path); the mask just gates where it lands.
    """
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
        k = max(4, strength // 10)
        small = cv2.resize(roi, (max(1, bw // k), max(1, bh // k)),
                           interpolation=cv2.INTER_LINEAR)
        blurred = cv2.resize(small, (bw, bh), interpolation=cv2.INTER_NEAREST)
        blurred = cv2.GaussianBlur(blurred, (5, 5), 0)  # soften block edges
    else:
        # Fast strong blur: downscale -> tiny gaussian -> upscale. Visually
        # equivalent to a huge gaussian kernel (all detail destroyed) at a
        # fraction of the cost — kernel-71 double-pass on 1080p ROIs made the
        # blur pass ~10x slower than the encode itself.
        s = _blur_factor(strength, bw, bh)         # downscale factor
        small = cv2.resize(roi, (max(1, bw // s), max(1, bh // s)),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        blurred = cv2.resize(small, (bw, bh), interpolation=cv2.INTER_LINEAR)
        k2 = _box_kernel(strength, bw, bh)
        noisy = cv2.blur(roi, (k2, k2))            # grain-matched box blur
        blurred = cv2.max(blurred, noisy)          # hide banding at ROI edges
    if alpha >= 0.999:
        eff = 1.0
    else:
        eff = float(min(1.0, max(0.0, alpha)))
    if mask is not None:
        # gate the blurred result to the (feathered) person shape.
        # mask = (mx0, my0, float32 0..1 feathered crop in frame coords),
        # pre-feathered ONCE at mask refresh (never per frame — feathering
        # 2M-pixel masks every frame made the blur pass 100x slower).
        # NOTE: the mask may sit PARTLY OUTSIDE the processed box (motion
        # compensation translates it with the person between refreshes), so
        # the blurred window is widened to the union of box+mask and only
        # the mask's support area is composited.
        mx0, my0, mf = mask
        ux0, uy0 = min(x0, mx0), min(y0, my0)
        ux1 = max(x1, mx0 + mf.shape[1])
        uy1 = max(y1, my0 + mf.shape[0])
        # motion-translated masks can poke past the frame edge; clamp the
        # union window to the frame or the two blur images disagree in size
        ux0, uy0 = max(0, ux0), max(0, uy0)
        ux1, uy1 = min(W, ux1), min(H, uy1)
        bw2, bh2 = ux1 - ux0, uy1 - uy0
        if bw2 < 4 or bh2 < 4:
            return
        roi_big = frame[uy0:uy1, ux0:ux1]
        # rebuild the blur over the enlarged window (same recipe as above)
        s = _blur_factor(strength, bw, bh)
        small = cv2.resize(roi_big, (max(1, bw2 // s), max(1, bh2 // s)),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        blurred_big = cv2.resize(small, (bw2, bh2), interpolation=cv2.INTER_LINEAR)
        k2 = _box_kernel(strength, bw, bh)
        noisy_big = cv2.blur(roi_big, (k2, k2))
        blurred_big = cv2.max(blurred_big, noisy_big)
        w = np.zeros((bh2, bw2), np.float32)
        wy0, wx0 = my0 - uy0, mx0 - ux0
        # mask crop may extend past the union window when the translation
        # pushed it off-frame; intersect it into the canvas
        sy0 = max(0, -wy0)
        sx0 = max(0, -wx0)
        dy0 = max(0, wy0)
        dx0 = max(0, wx0)
        hh = min(mf.shape[0] - sy0, bh2 - dy0)
        ww = min(mf.shape[1] - sx0, bw2 - dx0)
        if hh > 0 and ww > 0:
            w[dy0:dy0 + hh, dx0:dx0 + ww] = \
                mf[sy0:sy0 + hh, sx0:sx0 + ww]
        if eff < 0.999:
            w = w * eff
        # blendLinear(src1, src2, w1, w2) = src1*w1 + src2*w2:
        # where the mask is 1 (the person) use the BLURRED image
        frame[uy0:uy1, ux0:ux1] = cv2.blendLinear(blurred_big, roi_big, w,
                                                  1.0 - w)
        return
    if eff >= 0.999:
        frame[y0:y1, x0:x1] = blurred
    else:
        frame[y0:y1, x0:x1] = cv2.addWeighted(blurred, eff, roi, 1.0 - eff, 0)


# ------------------------------------------------------------------ person masks

MASK_EVERY = 6          # refresh seg masks every Nth frame (masks persist)
FORBID_DILATE = 10      # px margin around unverified persons' silhouettes


def _zero_forbidden(arr: np.ndarray, ax0: int, ay0: int, entry) -> None:
    """Zero `arr` (a crop placed at ax0, ay0 in frame coords) inside one
    forbidden entry: (x0, y0, x1, y1) rect or (x0, y0, x1, y1, bool mask)."""
    fx0, fy0, fx1, fy1 = (int(v) for v in entry[:4])
    ah, aw = arr.shape[:2]
    gx0, gy0 = max(ax0, fx0), max(ay0, fy0)
    gx1, gy1 = min(ax0 + aw, fx1), min(ay0 + ah, fy1)
    if gx1 <= gx0 or gy1 <= gy0:
        return
    dst = arr[gy0 - ay0:gy1 - ay0, gx0 - ax0:gx1 - ax0]
    if len(entry) > 4:
        sub = entry[4][gy0 - fy0:gy1 - fy0, gx0 - fx0:gx1 - fx0]
        dst[sub] = 0
    else:
        dst[...] = 0
MASK_DOWNSCALE = 2      # compute masks at half res, upscale for compositing
_SEG_MODEL: dict = {"model": None, "device": "cpu", "shape": None,
                    "imgsz": None}
SEG_IMGSZ = 768


def _seg_model(frame_shape: tuple | None = None):
    """Lazy YOLO-seg (nano) person segmenter, shared across calls
    (OpenVINO on the Iris Xe when available, IR at the frame's rect
    aspect so it sees exactly what the PyTorch path sees)."""
    import ov_accel
    shp = None
    if frame_shape is not None:
        shp = ov_accel.rect_shape(SEG_IMGSZ, frame_shape[1], frame_shape[0])
    if _SEG_MODEL["model"] is None or (shp and shp != _SEG_MODEL["shape"]):
        from ultralytics import YOLO

        from common import MODELS_DIR
        w = MODELS_DIR / "yolo11n-seg.pt"
        if not w.is_file():
            YOLO("yolo11n-seg.pt")   # triggers download to cwd/models
        use = shp or SEG_IMGSZ
        if ov_accel.torch_device() is not None:      # NVIDIA CUDA / Apple MPS
            model, dev = ov_accel.yolo_torch("yolo11n-seg.pt", "segment",
                                             ov_accel.torch_device())
        else:
            model, dev = ov_accel.yolo("yolo11n-seg.pt",
                                       use if ov_accel.ov_device() else SEG_IMGSZ,
                                       task="segment")
        _SEG_MODEL.update(model=model, device=dev, shape=shp,
                          imgsz=(list(use) if (str(dev).startswith("intel")
                                               and shp) else SEG_IMGSZ))
        print(f"Person segmenter: yolo11n-seg @ {use} on {dev}")
    return _SEG_MODEL["model"]


def _person_masks(frame: np.ndarray, boxes: list[Box],
                  pad: float = 0.06
                  ) -> tuple[dict[int, np.ndarray | None], list[tuple]]:
    """Person-shape masks + forbidden regions for the given boxes at this frame.

    ONE YOLO-seg pass for ALL boxes on this frame (crowd refreshes used to
    run one seg call per segment — 3-4 s/frame in focus windows). Runs at
    full resolution (half-res missed FG men on film grain, silently
    emptying the forbidden list; ~140 ms warm at 1080p, amortized over
    MASK_EVERY frames).

    Assignment safety (men must never be blurred):
      * CENTER-CORE rule — a seg instance can only be assigned to a box
        whose INNER-CORE (middle 60% of the UNPADDED box) contains the
        seg's center. A padded/EMA-lagged blur box can contain a neighbor
        standing beside the woman; his center sits in the padding ring,
        never her core, so he cannot be assigned as "her" even when her
        own seg instance is missing this frame (dancers occlude each other
        constantly).
      * For unassigned boxes, the fallback box-mask stays OUT of every
        unassigned seg rect (unverified persons = mostly men).
    Returns:
      assigned: {index into boxes: uint8 full-frame mask or None}
      forbidden: rects (x0,y0,x1,y1) of seg detections NOT assigned.
    """
    H, W = frame.shape[:2]
    if not boxes:
        return {}, []
    try:
        model = _seg_model(frame.shape[:2])
        res = model.predict(frame, classes=[0], conf=0.25,
                            imgsz=_SEG_MODEL["imgsz"], device=_SEG_MODEL["device"],
                            verbose=False)
        masks = res[0].masks
        boxes_out = res[0].boxes.xyxy.cpu().numpy()
        if masks is None or len(boxes_out) == 0:
            return {i: None for i in range(len(boxes))}, []
        seg_boxes = boxes_out   # full-res coordinates
    except Exception:
        return {i: None for i in range(len(boxes))}, []   # rect fallback

    mdata = masks.data.cpu().numpy()   # (n, h, w) 0..1
    n_seg = len(seg_boxes)
    assigned: dict[int, np.ndarray | None] = {}
    used: set[int] = set()

    def core_of(b: Box) -> tuple[float, float, float, float]:
        """Inner 60% of the UNPADDED box (padded ring excluded)."""
        x, y, w, h = b
        mx, my = w * 0.20, h * 0.20
        return (x + mx, y + my, x + w - mx, y + h - my)

    def in_core(j: int, b: Box) -> bool:
        sx0, sy0, sx1, sy1 = seg_boxes[j]
        scx, scy = (sx0 + sx1) / 2.0, (sy0 + sy1) / 2.0
        cx0, cy0, cx1, cy1 = core_of(b)
        return cx0 <= scx <= cx1 and cy0 <= scy <= cy1

    def seg_share(j: int, b: Box) -> float:
        """Fraction of seg instance j's bbox area inside blur box b."""
        sx0, sy0, sx1, sy1 = seg_boxes[j]
        ix0, iy0 = max(b[0], sx0), max(b[1], sy0)
        ix1, iy1 = min(b[0] + b[2], sx1), min(b[1] + b[3], sy1)
        iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
        return (iw * ih) / max(1e-6, (sx1 - sx0) * (sy1 - sy0))

    # pass 1: center-in-core containment (one seg per box, unambiguous)
    for bi, b in enumerate(boxes):
        cx, cy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
        best_j, best_d = -1, 10 ** 9
        for j in range(n_seg):
            if j in used or not in_core(j, b):
                continue
            scx, scy = (seg_boxes[j][0] + seg_boxes[j][2]) / 2.0, \
                       (seg_boxes[j][1] + seg_boxes[j][3]) / 2.0
            d = (cx - scx) ** 2 + (cy - scy) ** 2
            if d < best_d:
                best_d, best_j = d, j
        if best_j >= 0:
            used.add(best_j)
            m = (mdata[best_j] > 0.5).astype(np.uint8) * 255
            if m.shape[:2] != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            assigned[bi] = m
        else:
            assigned[bi] = None

    # pass 2: containment-IoU, still center-in-core (greedy), for boxes
    # whose own seg went missing this frame. No core-matching seg -> the
    # box stays UNASSIGNED (fallback mask minus forbidden rects); we never
    # borrow a neighbor's silhouette just because it overlaps the padding.
    for bi, b in enumerate(boxes):
        if assigned[bi] is not None:
            continue
        cx, cy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
        best_j, best_score = -1, 0.0
        for j in range(n_seg):
            if j in used or not in_core(j, b):
                continue
            if seg_share(j, b) < 0.55:
                continue
            sx0, sy0, sx1, sy1 = seg_boxes[j]
            ix0, iy0 = max(b[0], sx0), max(b[1], sy0)
            ix1, iy1 = min(b[0] + b[2], sx1), min(b[1] + b[3], sy1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter <= 0:
                continue
            a1 = b[2] * b[3]
            a2 = max(1e-6, (sx1 - sx0) * (sy1 - sy0))
            iou = inter / min(a1, a2)
            scx, scy = (sx0 + sx1) / 2.0, (sy0 + sy1) / 2.0
            dist = ((cx - scx) ** 2 + (cy - scy) ** 2) ** 0.5
            score = iou * 2.0 - dist / max(W, 1)
            if score > best_score:
                best_score, best_j = score, j
        if best_j >= 0:
            used.add(best_j)
            m = (mdata[best_j] > 0.5).astype(np.uint8) * 255
            if m.shape[:2] != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            assigned[bi] = m

    # unassigned seg detections = unverified persons (men / background):
    # every blur (shape mask or box fallback) must stay out of their
    # SILHOUETTE (dilated by FORBID_DILATE px for a safety margin). Cutting
    # their whole bounding RECTANGLE (old behaviour) removed half of a woman
    # whenever a neighbour's box overlapped her body (1:40 report).
    forbidden = []
    kern = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * FORBID_DILATE + 1, 2 * FORBID_DILATE + 1))
    for j in range(n_seg):
        if j in used:
            continue
        x0, y0, x1, y1 = (float(v) for v in seg_boxes[j])
        try:
            mj = (mdata[j] > 0.5).astype(np.uint8)
            if mj.shape[:2] != (H, W):
                mj = cv2.resize(mj, (W, H), interpolation=cv2.INTER_NEAREST)
            d = FORBID_DILATE
            rx0, ry0 = max(0, int(x0) - d), max(0, int(y0) - d)
            rx1, ry1 = min(W, int(x1) + d + 1), min(H, int(y1) + d + 1)
            sub = cv2.dilate(mj[ry0:ry1, rx0:rx1], kern) > 0
            if sub.any():
                forbidden.append((float(rx0), float(ry0), float(rx1),
                                  float(ry1), sub))
                continue
        except Exception:
            pass
        forbidden.append((x0, y0, x1, y1))   # no usable mask: whole rect
    return assigned, forbidden


def _feather_mask(m_uint8: np.ndarray | None,
                  feather: int = 9) -> tuple | None:
    """Prepare a seg mask for fast compositing: crop to its bounding box,
    feather edges once, return (x_offset, y_offset, float32 0..1 crop).
    None (no seg match) -> None (caller falls back to box-mask)."""
    if m_uint8 is None:
        return None
    ys, xs = np.nonzero(m_uint8)
    if len(ys) == 0:
        return None
    pad = feather + 4
    H, W = m_uint8.shape[:2]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(H, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(W, int(xs.max()) + 1 + pad)
    roi = m_uint8[y0:y1, x0:x1]
    mf = cv2.GaussianBlur(roi, (feather | 1, feather | 1), 0)
    return (int(x0), int(y0), mf.astype(np.float32) / 255.0)


def _clip_forbidden(mask: tuple, forbidden: list[tuple],
                    face_rects: list[tuple] | None = None) -> tuple:
    """Zero a feathered mask crop inside unverified-person rects and any
    unowned YuNet face rects (men)."""
    mx0, my0, mf = mask
    for rects in (forbidden, face_rects or []):
        for entry in rects or []:
            _zero_forbidden(mf, mx0, my0, entry)
    return mask


def _yunet_faces(frame: np.ndarray) -> list[tuple[float, float, float, float]]:
    """YuNet face rects (x0,y0,x1,y1) on this frame; [] on any failure."""
    try:
        import os
        from common import MODELS_DIR
        w_path = MODELS_DIR.parent / ".deepface" / "weights" / \
            "face_detection_yunet_2023mar.onnx"
        if not w_path.is_file():
            import os as _os
            cand = _os.path.expanduser("~") + "/.deepface/weights/" \
                "face_detection_yunet_2023mar.onnx"
            w_path = Path(cand)
        if not w_path.is_file():
            return []
        H, W = frame.shape[:2]
        det = cv2.FaceDetectorYN_create(str(w_path), "", (W, H),
                                        score_threshold=0.6)
        ok, faces = det.detect(frame)
        out = []
        if faces is not None:
            for f in faces:
                x, y, w, h = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                out.append((x, y, x + w, y + h))
        return out
    except Exception:
        return []


_YUNET_T = {"det": None, "frame": None}


def _yunet_faces_cached(frame: np.ndarray):
    """Reuse the detector object (construction is expensive)."""
    try:
        import os
        cand = os.path.expanduser("~") + "/.deepface/weights/" \
            "face_detection_yunet_2023mar.onnx"
        if not Path(cand).is_file():
            return []
        H, W = frame.shape[:2]
        if _YUNET_T["det"] is None:
            _YUNET_T["det"] = cv2.FaceDetectorYN_create(
                cand, "", (W, H), score_threshold=0.6)
        det = _YUNET_T["det"]
        if _YUNET_T["frame"] != (W, H):
            det.setInputSize((W, H))
            _YUNET_T["frame"] = (W, H)
        ok, faces = det.detect(frame)
        out = []
        if faces is not None:
            for f in faces:
                x, y, w, h = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                out.append((x, y, x + w, y + h))
        return out
    except Exception:
        return []


def _clip_faces(mask: tuple, face_rects: list[tuple],
                own_faces: list[tuple]) -> tuple:
    """Zero a feathered mask crop inside unowned face rects (YuNet)."""
    if not face_rects:
        return mask
    mx0, my0, mf = mask
    mh, mw = mf.shape[:2]
    mx1, my1 = mx0 + mw, my0 + mh
    for (fx0, fy0, fx1, fy1) in face_rects:
        gx0, gy0 = max(mx0, int(fx0)), max(my0, int(fy0))
        gx1, gy1 = min(mx1, int(fx1)), min(my1, int(fy1))
        if gx1 > gx0 and gy1 > gy0:
            mf[gy0 - my0:gy1 - my0, gx0 - mx0:gx1 - mx0] = 0.0
    return mask


def _box_mask(box: Box, forbidden: list[tuple], W: int, H: int,
              feather: int = 5, face_rects: list[tuple] | None = None
              ) -> tuple:
    """Rectangle fallback as a MASK: ones over the padded box, zeroed inside
    unverified-person rects AND unowned YuNet face rects. The old naked
    rectangle could cover the man standing next to the unverified woman;
    this one never paints into his silhouette or his face."""
    x, y, w, h = box
    px, py = w * 0.04, h * 0.04
    x0 = max(0, int(x - px))
    y0 = max(0, int(y - py))
    x1 = min(W, int(x + w + px))
    y1 = min(H, int(y + h + py))
    if x1 <= x0 or y1 <= y0:
        return None
    m = np.ones((y1 - y0, x1 - x0), np.uint8) * 255
    for rects in (forbidden, face_rects or []):
        for entry in rects or []:
            _zero_forbidden(m, x0, y0, entry)
    mf = cv2.GaussianBlur(m, (feather | 1, feather | 1), 0)
    return (x0, y0, mf.astype(np.float32) / 255.0)



_TARGET_CLF: dict = {"clf": None}
TARGET_BODY_MALE_P = 0.12   # same strong-male body cut as the man guard


def _target_vetoes(frame: np.ndarray, masks: list,
                   faces: list | None = None) -> list[bool]:
    """For each blur shape (x0, y0, float mask) about to be drawn: True if
    the person whose PIXELS form that shape is a man.

    * faces whose centre lies ON the shape's pixels (YuNet, full frame) are
      the shape's own faces: any of them classified Man (fused deepface +
      CLIP, P >= 0.85) -> veto.
    * CLIP whole-body check on the shape's OWN pixels (everything else
      greyed out, so neighbours cannot leak in): p_female <= 0.12 -> veto,
      even if a woman's face is also on it (merged silhouettes).
    A bounding-rectangle crop is NOT used: it contained neighbours' faces
    (false veto of a woman at 20 s, missed man at 130 s)."""
    out = [False] * len(masks)
    if faces is None:
        faces = _yunet_faces_cached(frame)
    H, W = frame.shape[:2]
    face_jobs, body_jobs = [], []          # (mask index, crop)
    for i, m in enumerate(masks):
        if m is None:
            continue
        mx0, my0, mf = m
        on = []
        for (fx0, fy0, fx1, fy1) in faces:
            cx, cy = int((fx0 + fx1) / 2) - mx0, int((fy0 + fy1) / 2) - my0
            if 0 <= cy < mf.shape[0] and 0 <= cx < mf.shape[1] and                     mf[cy, cx] > 0.5:
                on.append((fx0, fy0, fx1, fy1))
        for (fx0, fy0, fx1, fy1) in on:
            fw, fh = fx1 - fx0, fy1 - fy0
            x0 = int(max(0, fx0 - 0.8 * fw)); x1 = int(min(W, fx1 + 0.8 * fw))
            y0 = int(max(0, fy0 - 0.6 * fh)); y1 = int(min(H, fy1 + 1.6 * fh))
            if x1 - x0 >= 32 and y1 - y0 >= 32:
                face_jobs.append((i, frame[y0:y1, x0:x1]))
        # body check ALWAYS runs on the shape's own pixels: a merged
        # silhouette can carry a woman's face while being mostly a man's
        # body (130.5 s: p_female 0.08 with the woman's face on it)
        ys, xs = np.nonzero(mf > 0.5)
        if len(ys) == 0:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        gy0, gx0 = max(0, my0 + y0), max(0, mx0 + x0)
        gy1, gx1 = min(H, my0 + y1), min(W, mx0 + x1)
        if gx1 - gx0 < 32 or gy1 - gy0 < 32:
            continue
        crop = frame[gy0:gy1, gx0:gx1].copy()
        sub = mf[gy0 - my0:gy1 - my0, gx0 - mx0:gx1 - mx0] > 0.5
        crop[~sub] = 128                    # grey out everyone else
        body_jobs.append((i, crop))
    if face_jobs:
        try:
            if _TARGET_CLF["clf"] is None:
                _TARGET_CLF["clf"] = GenderClassifier(0.80)
            res = _TARGET_CLF["clf"].classify_many([c for _i, c in face_jobs])
            for (i, _c), (lab, p) in zip(face_jobs, res):
                if lab == "Man" and p >= 0.85:
                    out[i] = True
        except Exception:
            pass
    if body_jobs:
        try:
            import appearance_gender as ag
            crops = [c for _i, c in body_jobs]
            embs = ag.encode_crops(crops, upper_body=False)
            for (i, c), e in zip(body_jobs, embs):
                pf = float(ag.verdict_from_emb(e, ag.hair_heuristics(c))[2]
                           .get("p_female", 0.5))
                if pf <= TARGET_BODY_MALE_P:
                    out[i] = True
        except Exception:
            pass
    return out


def merge_intervals(ivs: list[tuple[int, int]], hold_frames: int = 0
                    ) -> list[list[int]]:
    """Merge [start, end] frame intervals; extend ends by hold_frames
    (hysteresis) first so near intervals fuse instead of flickering."""
    ext = sorted((int(s), int(e) + int(hold_frames)) for s, e in ivs)
    out: list[list[int]] = []
    for s, e in ext:
        if out and s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def build_focus_additions(segments: list["Segment"], fps: float,
                          min_uids: int = FOCUS_MIN_UIDS,
                          keep_top: int = 3,
                          window_sec: float = FOCUS_WINDOW_SEC,
                          bounds: list[int] | None = None
                          ) -> tuple[list["Segment"], list[dict]]:
    """Focus-mode: find crowd windows where >= min_uids distinct blur tracks
    are active within a sliding window; in those windows blur ALL tracks
    wholesale except the `keep_top` largest-area (principal) ones.

    Returns (extra_segments, window_report). Extra segments reuse the track's
    own uid so pass-2 ramps/EMA treat original + wholesale coverage as one
    continuous blur. Covers the flicker of briefly-detected background women
    in high-motion crowd shots.

    `bounds` (scene_cuts authority): windows are built scene-aligned
    (start clamped into the scene of its first frame) and every extra
    segment is clamped to its owning scene, so wholesale coverage can
    never bleed blur into the next/previous shot.
    """
    if not segments:
        return [], []
    win = max(2, int(window_sec * fps))
    by_uid: dict[int, list[Segment]] = {}
    for s in segments:
        by_uid.setdefault(s.uid, []).append(s)
    last_end = max(s.end for s in segments)
    first_start = min(s.start for s in segments)
    extra: list[Segment] = []
    report: list[dict] = []

    w0 = first_start
    while w0 <= last_end:
        w1 = w0 + win
        if bounds:
            from scene_cuts import clamp_span
            w0c, w1c = clamp_span(w0, w1 - 1, bounds)
            w1 = w1c + 1
            w0 = w0c
        active = {uid for uid, segs in by_uid.items()
                  if any(sg.start <= w1 and sg.end >= w0 for sg in segs)}
        if len(active) >= min_uids:
            # rank tracks by max box area inside the window (principal first)
            def max_area(uid: int) -> float:
                best = 0.0
                for sg in by_uid[uid]:
                    if sg.end < w0 or sg.start > w1:
                        continue
                    a0 = sg.box0[2] * sg.box0[3]
                    a1 = sg.box1[2] * sg.box1[3]
                    best = max(best, a0, a1)
                return best
            ranked = sorted(active, key=max_area, reverse=True)
            principals = set(ranked[:keep_top])
            mid = (w0 + w1) // 2
            covered = 0
            for uid in active:
                if uid in principals:
                    continue
                # nearest own segment to the window mid -> its box there
                # (0 distance when mid lies inside the segment; the old key
                # was negated and picked the FARTHEST segment)
                sg = min(by_uid[uid],
                         key=lambda g: 0 if g.start <= mid <= g.end
                         else min(abs(mid - g.start), abs(mid - g.end)))
                t = 0.0 if sg.end <= sg.start else (
                    min(1.0, max(0.0, (mid - sg.start) / (sg.end - sg.start))))
                box = tuple(float(np.interp(t, [0, 1], [sg.box0[i], sg.box1[i]]))
                            for i in range(4))
                extra.append(Segment(uid, w0, w1 - 1, box, box, 1.0,
                                     scene=w0))
                covered += 1
            report.append({"window_frames": [int(w0), int(w1)],
                           "window_sec": [round(w0 / fps, 1), round(w1 / fps, 1)],
                           "tracks": len(active),
                           "wholesale_covered": covered,
                           "principals_kept": sorted(principals)})
            w0 = w1  # continue after this window (merged windows chain below)
        else:
            w0 += win // 2   # 50% overlap scan
    # merge adjacent same-uid extra segments into one continuous cover
    extra.sort(key=lambda s: (s.uid, s.start))
    merged: list[Segment] = []
    for s in extra:
        if merged and merged[-1].uid == s.uid and s.start <= merged[-1].end + 1 \
                and merged[-1].scene == s.scene:
            m = merged[-1]
            merged[-1] = Segment(m.uid, m.start, max(m.end, s.end),
                                 m.box0, s.box1, 1.0, scene=m.scene)
        else:
            merged.append(s)
    return merged, report


# --------------------------------------------------------------------------- encoder

_ENC_OK: dict = {}
HW_ENCODERS = ("hevc_nvenc", "hevc_qsv", "hevc_amf", "hevc_videotoolbox")


def encoder_works(ffmpeg_bin: Path, name: str) -> bool:
    """True if ffmpeg can actually encode with `name` on THIS machine (the
    encoder being compiled in is not enough: it needs the GPU + driver)."""
    if name in _ENC_OK:
        return _ENC_OK[name]
    try:
        p = subprocess.run(
            [str(ffmpeg_bin), "-v", "error", "-f", "lavfi", "-i",
             "testsrc2=duration=0.2:size=256x256:rate=10",
             "-pix_fmt", "nv12", "-c:v", name, "-f", "null", "-"],
            capture_output=True, timeout=60)
        ok = p.returncode == 0
    except Exception:
        ok = False
    _ENC_OK[name] = ok
    return ok


def qsv_supported(ffmpeg_bin: Path) -> bool:
    return encoder_works(ffmpeg_bin, "hevc_qsv")


def encoder_args(ffmpeg_bin: Path, mode: str = "auto", crf: int = 26,
                 preset: str = "veryfast") -> list[str]:
    """HEVC encoder for this machine. auto: the first WORKING hardware
    encoder of NVIDIA NVENC / Intel Quick Sync / AMD AMF / Apple
    VideoToolbox (Apple first on macOS), else libx265 on the CPU.
    `crf` maps to each encoder's constant-quality knob."""
    import platform
    if mode != "x265":
        order = list(HW_ENCODERS)
        if platform.system() == "Darwin":
            order = ["hevc_videotoolbox"] + order[:-1]
        if mode in HW_ENCODERS:
            order = [mode]
        for name in order:
            if not encoder_works(ffmpeg_bin, name):
                continue
            print(f"Encoder: {name} (hardware)")
            if name == "hevc_nvenc":
                return ["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "vbr",
                        "-cq", str(crf), "-b:v", "0"]
            if name == "hevc_qsv":
                return ["-c:v", "hevc_qsv", "-preset", "medium",
                        "-global_quality", str(crf)]
            if name == "hevc_amf":
                return ["-c:v", "hevc_amf", "-quality", "quality",
                        "-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf)]
            if name == "hevc_videotoolbox":
                # q:v 1..100 (higher = better); crf 24 -> ~58
                q = int(max(1, min(100, 106 - 2 * crf)))
                return ["-c:v", "hevc_videotoolbox", "-q:v", str(q),
                        "-tag:v", "hvc1"]
    print(f"Encoder: libx265 preset={preset} crf={crf} (CPU)")
    return ["-c:v", "libx265", "-preset", preset, "-crf", str(crf),
            "-x265-params", "log-level=error"]


# --------------------------------------------------------------------------- models

class PersonDetector:
    """Ultralytics YOLO person detector on CPU."""

    def __init__(self, weights: str = "yolo11n.pt", conf: float = 0.35, imgsz: int = 480):
        from ultralytics import YOLO

        import ov_accel
        self.conf = conf
        self.imgsz = imgsz
        target = MODELS_DIR / weights
        if not target.is_file():
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            try:
                YOLO(str(target))  # auto-downloads to path
                print(f"YOLO weights cached at {target}")
            except Exception:
                print("Could not pre-place weights in models/, using default download")
        # Iris Xe via OpenVINO when available (HALAL_ACCEL=off -> PyTorch
        # CPU). The IR is built lazily for the first frame's aspect ratio.
        self.weights = weights
        self.model = None
        self.device = "cpu"
        self._shape = None
        self._ov = ov_accel.ov_device()   # accelerator fixed at creation
        self._torch = ov_accel.torch_device()

    def _ensure(self, frame: np.ndarray):
        H, W = frame.shape[:2]
        import ov_accel
        shp = ov_accel.rect_shape(self.imgsz, W, H)
        if self.model is None or shp != self._shape:
            if self._torch is not None:          # NVIDIA CUDA / Apple MPS
                self.model, self.device = ov_accel.yolo_torch(
                    self.weights, device=self._torch)
            elif self._ov is None:
                self.model, self.device = ov_accel.yolo_torch(self.weights)
            else:
                self.model, self.device = ov_accel.yolo(self.weights, shp,
                                                        task="detect")
            self._shape = shp
            print(f"Person detector: {self.weights} @ {shp[1]}x{shp[0]} "
                  f"on {self.device}")

    def detect(self, frame: np.ndarray) -> list[tuple[Box, float]]:
        self._ensure(frame)
        res = self.model.predict(
            frame, classes=[0], conf=self.conf,
            imgsz=(list(self._shape) if str(self.device).startswith("intel")
                   else self.imgsz),
            device=self.device, verbose=False,
        )
        out: list[tuple[Box, float]] = []
        for b in res[0].boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append(((x1, y1, x2 - x1, y2 - y1), float(b.conf[0])))
        return out


_GENDER_LOADED_MSG = {"done": False}

# Gender fusion thresholds (deepface P(Woman) + CLIP head P(woman)); see
# GenderClassifier._fused_view. Calibrated on Godfather (166 faces).
FUSE_CLIP_WOMAN = 0.95   # CLIP alone may call Woman at/above this ...
FUSE_DEEP_MIN_PW = 0.02  # ... unless deepface is ultra-sure Man (P(W) < 0.02)
FUSE_CLIP_AGREE = 0.80   # deepface Woman >= threshold also needs CLIP >= this
FUSE_CLIP_MAN = 0.05     # CLIP at/below this is a Man vote by itself


def gender_fusion_on() -> bool:
    return os.environ.get("HALAL_GENDER_FUSION", "1") not in ("0", "false", "False")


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
        self._runner = None
        self._pf = None

    def _lazy(self):
        """deepface face extraction (YuNet + alignment) + gender runner.
        The gender network itself runs batched via ov_accel (Iris Xe when
        available, TensorFlow CPU otherwise)."""
        if self._deepface is None and not self.failed:
            try:
                from deepface.modules import detection, preprocessing

                import ov_accel
                self._runner = ov_accel.gender_runner()
                self._deepface = (detection, preprocessing)
                if not _GENDER_LOADED_MSG["done"]:
                    print("deepface gender model loaded "
                          f"({ov_accel.describe()})")
                    _GENDER_LOADED_MSG["done"] = True
            except Exception as e:
                self.failed = True
                print(f"deepface unavailable ({type(e).__name__}: {e})")
                print("-> FAIL-OPEN: gender unknown, NO ONE will be blurred")
        return self._deepface

    @staticmethod
    def _shrink_for_gender(crop_bgr: np.ndarray, max_side: int = 320) -> np.ndarray:
        """Downscale large person crops before face+gender (detector speed)."""
        h, w = crop_bgr.shape[:2]
        m = max(h, w)
        if m <= max_side:
            return crop_bgr
        scale = max_side / float(m)
        nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
        return cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    # A face counts as THIS person's only if its centre sits in the middle
    # band of the person crop. In crowds a YOLO box often contains a
    # neighbour's face near its edge; voting on it would give one person
    # another person's gender (a woman's face behind a man -> man blurred).
    OWN_FACE_X_BAND = (0.20, 0.80)

    @classmethod
    def _owned_face(cls, results: list, img: np.ndarray):
        """Largest detected face whose centre lies in the crop's middle
        horizontal band; None when every face is off-centre."""
        h, w = img.shape[:2]
        lo, hi = cls.OWN_FACE_X_BAND
        best, best_area = None, -1.0
        for r in results:
            reg = r.get("region") or {}
            try:
                fx, fw = float(reg["x"]), float(reg["w"])
                fh = float(reg.get("h", fw))
            except (KeyError, TypeError, ValueError):
                continue
            if fw <= 0 or fh <= 0 or fw >= w * 0.98:
                # no usable region (deepface returns the full image when no
                # face was located) -> not an owned face
                continue
            cx = (fx + fw / 2.0) / max(1.0, w)
            if not (lo <= cx <= hi):
                continue
            if fw * fh > best_area:
                best, best_area = r, fw * fh
        return best

    def _face_input(self, view_bgr: np.ndarray):
        """YuNet + align on one view -> (gender-net input, head crop) for the
        OWNED face, or None when no owned face is found.

        gender-net input: 224x224 BGR 0..1, exactly deepface.analyze's
        preprocessing. head crop: face box + 60% margin (hair) cut from the
        full-resolution view, for the CLIP face check."""
        detection, preprocessing = self._deepface
        img = self._shrink_for_gender(view_bgr)
        try:
            objs = detection.extract_faces(
                img_path=img, detector_backend="yunet",
                enforce_detection=True, grayscale=False, align=True,
                expand_percentage=0, anti_spoofing=False)
        except Exception:
            return None
        wrapped = [{"region": o.get("facial_area") or {}, "_o": o}
                   for o in objs]
        own = self._owned_face(wrapped, img)
        if own is None:
            return None
        face = own["_o"].get("face")
        if face is None or face.shape[0] == 0 or face.shape[1] == 0:
            return None
        face = face[:, :, ::-1]  # rgb -> bgr (as deepface.analyze)
        x224 = preprocessing.resize_image(img=face, target_size=(224, 224))[0]
        fa = own["region"]
        s = view_bgr.shape[0] / float(img.shape[0])
        fx, fy, fw, fh = (float(fa["x"]) * s, float(fa["y"]) * s,
                          float(fa["w"]) * s, float(fa["h"]) * s)
        m = 0.6
        hx0, hy0 = int(max(0, fx - m * fw)), int(max(0, fy - m * fh))
        hx1 = int(min(view_bgr.shape[1], fx + fw * (1 + m)))
        hy1 = int(min(view_bgr.shape[0], fy + fh * (1 + m)))
        head = view_bgr[hy0:hy1, hx0:hx1]
        if head.size == 0:
            head = view_bgr
        return x224, head

    def _views(self, crop_bgr: np.ndarray) -> list[np.ndarray]:
        H = crop_bgr.shape[0]
        # Faces sit in the upper part of YOLO person boxes; a taller second
        # view retries partial faces on film grain (wedding bride miss).
        views = []
        for frac in (0.55, 0.70):
            u = crop_bgr[: max(32, int(H * frac)), :]
            if u.shape[0] >= 32 and u.shape[1] >= 32:
                views.append(u)
        return views or [crop_bgr]

    def _fused_view(self, pw: float, c: float | None
                    ) -> tuple[str | None, float]:
        """One owned face: deepface P(Woman) `pw` + CLIP head P(woman) `c`.

        Woman needs AGREEMENT-STYLE evidence:
          * CLIP >= 0.95 and deepface not ultra-sure Man (P(W) >= 0.02), or
          * deepface P(W) >= threshold and CLIP >= 0.80
        Man: CLIP <= 0.05, or deepface P(Man) >= 0.85 with CLIP < 0.5.
        Anything else is uncertain (fail-open)."""
        pm = 1.0 - pw
        if c is None:                       # CLIP unavailable: legacy rules
            if pw >= self.threshold:
                return "Woman", pw
            if pm >= 0.85:
                return "Man", pm
            return None, pw
        if c <= FUSE_CLIP_MAN or (pm >= 0.85 and c < 0.5):
            return "Man", max(pm, 1.0 - c)
        if (c >= FUSE_CLIP_WOMAN and pw >= FUSE_DEEP_MIN_PW) or \
                (pw >= self.threshold and c >= FUSE_CLIP_AGREE):
            return "Woman", max(pw, c)
        return None, max(pw, c) if c < 0.5 else pw

    def classify_many(self, crops: list[np.ndarray]
                      ) -> list[tuple[str | None, float]]:
        """Classify several person crops with ONE batched gender call (+ one
        batched CLIP head call when fusion is on).

        Fusion (default, HALAL_GENDER_FUSION=1): each view's owned face is
        scored by deepface AND by CLIP on the head crop (_fused_view). A
        crop is Woman only if some view is Woman and NO view is Man (any
        disagreement -> uncertain); Man if some view is Man and none Woman.
        deepface alone mislabelled women as Man at P >= 0.93 and a man/boy
        as Woman at 0.84-0.87 on this film; CLIP on the head caught both.
        HALAL_GENDER_FUSION=0: the historical deepface-only rules.
        """
        out: list[tuple[str | None, float]] = [(None, 0.0)] * len(crops)
        m = self._lazy()
        if m is None:
            return out
        faces: list[np.ndarray] = []
        heads: list[np.ndarray] = []
        face_head: list[int] = []            # face index -> head index
        slots: list[list[int | None]] = []   # per crop: face index per view
        for crop in crops:
            per_view: list[int | None] = []
            if crop is None or crop.size == 0 or crop.shape[0] < 32 \
                    or crop.shape[1] < 32:
                slots.append(per_view)
                continue
            # both views show the SAME owned face (the 0.55 view is the top
            # of the 0.70 view): one CLIP head score per person, not per view
            head_i = None
            for view in self._views(crop):
                r = self._face_input(view)
                if r is None:
                    per_view.append(None)
                else:
                    per_view.append(len(faces))
                    faces.append(r[0])
                    if head_i is None:
                        head_i = len(heads)
                        heads.append(r[1])
                    face_head.append(head_i)
            slots.append(per_view)
        probs = None
        clip_w: list[float] | None = None
        if faces:
            try:
                # decision boundaries on P(Woman) (deepface): legacy 0.5 /
                # threshold / Man 0.85 (0.15) / 0.95 (0.05) and fusion 0.02.
                # Faces near any of them get exact FP32.
                bnds = (0.5, float(self.threshold), 0.15, 0.05,
                        FUSE_DEEP_MIN_PW)
                probs = np.asarray(self._runner(np.stack(faces), bnds),
                                   dtype=np.float32).reshape(len(faces), -1)
            except Exception as e:
                print(f"gender inference failed ({type(e).__name__}: {e}) "
                      f"-> uncertain")
                probs = None
            if probs is not None and gender_fusion_on():
                try:
                    import appearance_gender as ag
                    clip_w = ag.face_woman_scores(heads)
                except Exception as e:
                    if not _GENDER_LOADED_MSG.get("clip_warned"):
                        print(f"CLIP face check unavailable ({type(e).__name__}: "
                              f"{e}) -> deepface-only rules")
                        _GENDER_LOADED_MSG["clip_warned"] = True
                    clip_w = None
        if probs is None:
            return out
        if not gender_fusion_on() or clip_w is None:
            return self._legacy_decide(slots, probs)
        for ci, per_view in enumerate(slots):
            woman, man, unc = [], [], []
            for fi in per_view:
                if fi is None:
                    continue
                pw = float(probs[fi][0])
                lab, conf = self._fused_view(pw, clip_w[face_head[fi]])
                (woman if lab == "Woman" else man if lab == "Man"
                 else unc).append(conf)
            if woman and not man:
                out[ci] = ("Woman", max(woman))
            elif man and not woman:
                out[ci] = ("Man", max(man))
            elif woman and man:
                out[ci] = (None, 0.5)       # views disagree -> fail-open
            elif unc:
                out[ci] = (None, max(unc))
            else:
                out[ci] = (None, 0.0)
        return out

    def _legacy_decide(self, slots, probs) -> list[tuple[str | None, float]]:
        """Historical deepface-only decision rules (HALAL_GENDER_FUSION=0)."""
        out: list[tuple[str | None, float]] = []
        labels = ("Woman", "Man")
        for per_view in slots:
            best_woman: float | None = None
            best_man: float | None = None
            decided = None
            for fi in per_view:
                if fi is None:
                    continue
                p = probs[fi][:2]
                k = int(np.argmax(p))
                dom, conf = labels[k], float(p[k])
                if dom == "Woman":
                    if conf >= self.threshold:
                        decided = ("Woman", conf)
                        break
                    if best_woman is None or conf > best_woman:
                        best_woman = conf
                elif conf >= 0.85:
                    if best_man is None or conf > best_man:
                        best_man = conf
                if best_man is not None and best_man >= 0.95:
                    break
            if decided is not None:
                out.append(decided)
            elif best_woman is not None:
                out.append((None, best_woman))
            elif best_man is not None:
                out.append(("Man", best_man))
            else:
                out.append((None, 0.0))
        return out

    # ---- per-frame prefetch: callers that will classify several boxes of
    # the SAME frame one by one (sparse detect) call prefetch() first so all
    # faces go through the GPU in one batch; classify(crop) then hits the
    # cache. The cache holds a reference to the frame so its memory (and the
    # crop pointers used as keys) cannot be recycled while cached.
    def prefetch(self, frame: np.ndarray, boxes: list[Box]) -> None:
        crops = [self.person_crop(frame, b) for b in boxes]
        res = self.classify_many(crops)
        cache = {}
        for c, r in zip(crops, res):
            k = self._crop_key(c, frame)
            if k is not None:
                cache[k] = r
        self._pf = (frame, cache)

    def clear_prefetch(self) -> None:
        self._pf = None

    @staticmethod
    def _crop_key(crop: np.ndarray, frame: np.ndarray):
        if crop is None or crop.base is not frame or crop.size == 0:
            return None
        off = crop.__array_interface__["data"][0] - \
            frame.__array_interface__["data"][0]
        return (off, crop.shape)

    def classify(self, crop_bgr: np.ndarray) -> tuple[str | None, float]:
        """Classify a person-box crop. Returns ("Woman"|"Man"|None, conf 0..1).

        Live film grain / crowds: whole-body or OpenCV-face fallbacks bias
        hard toward Man, so only an OWNED, aligned YuNet face votes; weak
        Man is uncertain (fail-open)."""
        self.count += 1
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 32 \
                or crop_bgr.shape[1] < 32:
            self.errors += 1
            return None, 0.0
        pf = getattr(self, "_pf", None)
        if pf is not None:
            k = self._crop_key(crop_bgr, pf[0])
            if k is not None and k in pf[1]:
                res = pf[1][k]
                if res[0] is None and res[1] == 0.0:
                    self.errors += 1
                return res
        try:
            res = self.classify_many([crop_bgr])[0]
        except Exception:
            self.errors += 1
            return None, 0.0
        if res[0] is None and res[1] == 0.0:
            self.errors += 1
        return res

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
    scene: int = -1     # first frame of the owning scene (-1 = unknown)
    no_hold: bool = False  # man-guard verified explicit end: no pass-2 hold

    def __post_init__(self):
        # Legacy call sites construct Segment positionally; default scene to
        # the segment's own start when not provided (blur_pass treats
        # scene<0 as "no boundary info" and keeps old behavior).
        if self.scene < 0:
            self.scene = self.start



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
    best_woman_crop: object | None = None             # np.ndarray | None
    best_woman_conf: float = 0.0
    woman_crops: list = field(default_factory=list)   # up to 3 (score, crop)
    wd14_note: str = ""

    def add_vote(self, label: str | None, conf: float, frame_idx: int,
                 crop_bgr=None, gate_crop=None) -> None:
        self.detections += 1
        self.votes[label or "uncertain"] += 1
        self.conf_sum += conf
        self.conf_max = max(self.conf_max, conf)
        if label == "Woman":
            self.confs_woman.append(conf)
            # Keep up to 3 temporally spaced BODY crops for the WD14/fitna
            # gate (gate_crop). Head-only crops miss curve tags.
            gcrop = gate_crop if gate_crop is not None else crop_bgr
            if gcrop is not None:
                ch, cw = gcrop.shape[:2]
                side = min(ch, cw)
                entry = (frame_idx, side, conf, gcrop.copy())
                if not self.woman_crops:
                    self.woman_crops = [entry]
                else:
                    # replace nearest frame if within 8 frames; else append
                    near_i = None
                    for i, (fi, *_rest) in enumerate(self.woman_crops):
                        if abs(fi - frame_idx) <= 8:
                            near_i = i
                            break
                    if near_i is not None:
                        old = self.woman_crops[near_i]
                        if side + 0.01 * conf >= old[1] + 0.01 * old[2]:
                            self.woman_crops[near_i] = entry
                    else:
                        self.woman_crops.append(entry)
                    # keep at most 3, preferring spread + size
                    if len(self.woman_crops) > 3:
                        self.woman_crops.sort(key=lambda x: -x[1])
                        self.woman_crops = self.woman_crops[:3]
                self.woman_crops.sort(key=lambda x: x[0])
                best = max(self.woman_crops, key=lambda x: x[1] + 0.01 * x[2])
                self.best_woman_conf = best[2]
                self.best_woman_crop = best[3]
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
            #  * FINAL GATE: WD14 1girl must clearly beat 1boy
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
                from anime_models import confirm_woman_wd14
                crops = ([c for *_, c in self.woman_crops]
                         or ([self.best_woman_crop]
                             if self.best_woman_crop is not None else []))
                if len(crops) < ANIME_WD14_MIN_CROPS:
                    self.best_woman_crop = None
                    self.woman_crops = []
                    self.decision = (f"skip (only {len(crops)} WD14 crops "
                                     f"< {ANIME_WD14_MIN_CROPS})")
                    return "skip"
                notes = []
                ok_all = True
                for crop in crops:
                    ok, pg, pb, note = confirm_woman_wd14(
                        crop,
                        min_girl=ANIME_WD14_MIN_GIRL,
                        margin=ANIME_WD14_GIRL_MARGIN,
                        min_side=ANIME_WD14_MIN_SIDE,
                        require_fitna=ANIME_REQUIRE_FITNA,
                        min_fitna=ANIME_MIN_FITNA)
                    notes.append(note)
                    if not ok:
                        ok_all = False
                        self.wd14_note = note
                        break
                else:
                    self.wd14_note = (f"{notes[0]} (n={len(crops)} crops)"
                                     if notes else "no crop")
                # free crop memory after the gate
                self.best_woman_crop = None
                self.woman_crops = []
                if not ok_all or not notes:
                    self.decision = f"skip ({self.wd14_note or 'WD14 no crop'})"
                    return "skip"
                self.decision = (f"blur (anime: Woman {w}x mean P={woman_mean:.2f} "
                                 f">= {ANIME_MIN_MEAN_PWOMAN}, {self.wd14_note}, "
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
        if getattr(args, "anime_body_fusion", False):
            # body-fused classifier: face model + hair heuristic (+ optional
            # danbooru tagger via HALAL_ANIME_TAGGER=1) - recovers tiny/
            # androgynous faces that the head-only model misses
            import os

            from anime_models import AnimeFusedGenderClassifier
            classifier = AnimeFusedGenderClassifier(
                threshold=args.gender_threshold,
                use_tagger=bool(os.environ.get("HALAL_ANIME_TAGGER")))
        else:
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

            # open/update tracks; classify each detection once (all live
            # boxes of this frame batched through the gender model first)
            if args.style != "anime" and hasattr(classifier, "prefetch") \
                    and boxes:
                classifier.prefetch(frame, boxes)
            for j, m in enumerate(mapping):
                box, conf = dets[j]
                vote_crop = extract_face_or_person(classifier, frame, box, args.style)
                label, gconf = classifier.classify(vote_crop)
                gate_crop = None
                if args.style == "anime" and label == "Woman":
                    # torso crop for fitna/curve WD14 gate
                    bb = AnimeGenderClassifier.face_to_character_box(
                        box, W, H,
                        width_scale=args.anime_body_width_scale,
                        height_scale=args.anime_body_height_scale)
                    bx, by, bw, bh = (int(v) for v in bb)
                    gate_crop = frame[max(0, by):min(H, by + bh),
                                      max(0, bx):min(W, bx + bw)]
                if m >= 0 and m in matched_prev:
                    uid = t_uid[m]
                    audits[uid].add_vote(label, gconf, idx, vote_crop, gate_crop)
                    # close the previous piece (last det -> now)
                    segments.append(Segment(uid, t_det[m], idx, t_box[m], box, conf))
                else:
                    uid = next_uid
                    next_uid += 1
                    audits[uid] = TrackAudit(uid=uid, first_frame=idx, last_frame=idx)
                    audits[uid].add_vote(label, gconf, idx, vote_crop, gate_crop)
                n_uid.append(uid)
                n_box.append(box)
                n_det.append(idx)
                n_conf.append(conf)

            t_uid, t_box, t_det, t_conf = n_uid, n_box, n_det, n_conf
            prev_boxes = boxes
            if hasattr(classifier, "clear_prefetch"):
                classifier.clear_prefetch()
        idx += 1
        pbar.update(1)
    pbar.close()

    # close remaining open tracks
    for pi_pos in range(len(t_uid)):
        close_track(pi_pos, idx)

    # Anime: mid-frame WD14 recheck on the LARGEST face in frame.
    # Stored vote-crops can be a lucky feminine angle of a male; the
    # dominant face at mid-track is a second independent gate.
    if args.style == "anime":
        from anime_models import AnimeGenderClassifier, confirm_woman_wd14
        print("WD14 mid-frame recheck on blur candidates...")
        n_revoked = 0
        for uid, a in audits.items():
            if not a.decision.startswith("blur"):
                continue
            mid = ((a.first_frame or 0) + (a.last_frame or 0)) // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
            ok, frame = cap.read()
            if not ok:
                a.decision = "skip (WD14 recheck: no frame)"
                n_revoked += 1
                continue
            faces = detector.detect(frame)
            if not faces:
                a.decision = "skip (WD14 recheck: no face)"
                n_revoked += 1
                continue
            box, _ = max(faces, key=lambda d: d[0][2] * d[0][3])
            crop = AnimeGenderClassifier.head_crop(frame, box)
            # Body crop for fitna/curves (head-only misses silhouette tags)
            body = AnimeGenderClassifier.face_to_character_box(
                box, frame.shape[1], frame.shape[0],
                width_scale=args.anime_body_width_scale,
                height_scale=args.anime_body_height_scale)
            bx, by, bw, bh = (int(v) for v in body)
            H0, W0 = frame.shape[:2]
            body_crop = frame[max(0, by):min(H0, by + bh),
                              max(0, bx):min(W0, bx + bw)]
            ok2, _pg, _pb, note = confirm_woman_wd14(
                body_crop if body_crop.size else crop,
                min_girl=ANIME_WD14_MIN_GIRL,
                margin=ANIME_WD14_GIRL_MARGIN,
                min_side=ANIME_WD14_MIN_SIDE,
                require_fitna=ANIME_REQUIRE_FITNA,
                min_fitna=ANIME_MIN_FITNA)
            if not ok2:
                a.decision = f"skip (WD14 recheck: {note})"
                a.wd14_note = note
                n_revoked += 1
        print(f"WD14 recheck revoked {n_revoked} blur track(s)")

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
        "wd14_min_girl": ANIME_WD14_MIN_GIRL,
        "wd14_girl_margin": ANIME_WD14_GIRL_MARGIN,
        "wd14_min_side": ANIME_WD14_MIN_SIDE,
        "require_fitna": ANIME_REQUIRE_FITNA,
        "min_fitna": ANIME_MIN_FITNA,
        "rationale": "blur ONLY high-fitna curved anime girls; men never; "
                     "ordinary/manager girls skipped via WD14 curve score",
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
            "wd14": a.wd14_note or None,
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
              W: int, H: int, fps: float, total: int,
              bounds: list[int] | None = None) -> int:
    by_frame: dict[int, list[Segment]] = {}
    for s in segments:
        by_frame.setdefault(s.start, []).append(s)

    # --- blur UX precompute -------------------------------------------------
    # 0) scene-clamp safety net: EVERY segment (detect, cleanup, recall,
    #    focus-mode) is forced inside the scene it belongs to, and each
    #    segment remembers its scene so the hold cannot wander across a cut.
    if bounds:
        from scene_cuts import clamp_segments, scene_of
        clamp_segments(segments, bounds, last_frame=int(total - 1) if total else None)
        for s in segments:
            s0, _ = scene_of(s.start, bounds)
            s.scene = int(s0)

    # 1) hysteresis: extend each segment by BLUR_HOLD_SEC (and re-merge) so
    #    the blur lingers ~0.5s after a woman leaves before dropping.
    #    Hold is intersected with the owning scene: [start, end+hold] can
    #    never cross the next scene boundary (root cause of "blur starts in
    #    the scene BEFORE the women").
    hold = int(round(BLUR_HOLD_SEC * fps))
    ramp = max(1, int(round(BLUR_RAMP_SEC * fps)))
    if bounds:
        def hold_iv(s: Segment) -> tuple[int, int]:
            h = 0 if s.no_hold else hold
            _s0, s1 = scene_of(s.start, bounds)
            return (s.start, min(s.end + h, s1 - 1,
                                 int(total - 1) if total else s.end + h))
    else:
        def hold_iv(s: Segment) -> tuple[int, int]:
            return (s.start, s.end + (0 if s.no_hold else hold))
    ext_ivs = merge_intervals([hold_iv(s) for s in segments])
    # map uid -> its segments (extended intervals re-pair with nearest uid)
    uid_ivs: dict[int, list[list[int]]] = {}
    for s in segments:
        a, b = hold_iv(s)
        ivs = uid_ivs.setdefault(s.uid, [])
        for iv in ivs:
            if a <= iv[1] + 1 and b >= iv[0] - 1:
                iv[0], iv[1] = min(iv[0], a), max(iv[1], b)
                break
        else:
            ivs.append([a, b])
    # 2) EMA tables: for each uid, an EMA-smoothed box timeline at 0.5x fps
    #    resolution; pass 2 reads it via linear interp on sampled boxes.
    ema_tables: dict[int, list[tuple[int, Box]]] = _ema_tables(segments, fps)

    # 3) person masks (mask-gated blur): blur only the person's own silhouette
    #    inside the box so a neighboring man stays clean (user round 3).
    masks_on = getattr(args, "person_masks", True)
    if masks_on:
        try:
            _seg_model((H, W))
        except Exception as e:
            print(f"person masks unavailable ({type(e).__name__}: {e}) "
                  f"-> rectangle blur fallback")
            masks_on = False

    running: list[list] = []   # [seg, iv, feathered_mask_or_None, mgen]
    enc = encoder_args(ffmpeg(), args.encoder, args.crf, args.preset)
    # exact rational rate (24000/1001, not 23.976024) + source colour tags
    rate = getattr(args, "fps_rational", None) or f"{fps:.6f}"
    # Convert BGR back to standard 4:2:0 YUV EXPLICITLY. Without this,
    # hevc_qsv accepted the RGB frames as-is and wrote 4:4:4 RGB-in-HEVC
    # (pix_fmt yuv444p, matrix gbr) that TVs/phones cannot play. OpenCV's
    # decoder converts with BT.601 coefficients (measured: exact match), so
    # BT.601 here restores the source's original YUV values; the source's
    # own colour tags (e.g. bt709) are then correct for the output.
    yuv = "yuv420p" if "libx265" in enc else "nv12"   # hw encoders: nv12
    vf = f"scale=out_color_matrix=bt601:out_range=tv,format={yuv}"
    tags = getattr(args, "color_args", None) or ["range=tv"]
    vf += ",setparams=" + ":".join(tags)
    cmd = [str(ffmpeg()), "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", rate, "-i", "-",
           "-an", "-sn", "-dn", "-vf", vf, *enc, str(dst)]
    print("+ " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Compositing runs on a CPU thread pool while the main thread decodes
    # and refreshes masks on the GPU (OpenCV/numpy release the GIL), so CPU
    # cores and the Iris Xe work at the same time. Frames are written to
    # the encoder strictly in order; the queue bounds memory.
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    n_threads = max(1, int(os.environ.get(
        "HALAL_BLUR_THREADS", str(max(2, min(8, (os.cpu_count() or 4) // 2))))))
    pool = ThreadPoolExecutor(max_workers=n_threads)
    pending: deque = deque()
    max_pending = n_threads * 3

    def _composite(frm, ops):
        for (b, a, mk) in ops:
            blur_region(frm, b, args.blur_strength, args.blur_mode, a, mask=mk)
        return frm.tobytes()

    def _drain(keep: int) -> None:
        while len(pending) > keep:
            proc.stdin.write(pending.popleft().result())

    cap = cv2.VideoCapture(str(src))
    limit = int((args.max_seconds or 10 ** 9) * fps)
    n_blur = 0
    n_masked = 0
    n_vetoed = 0
    pbar = tqdm(total=min(total, limit) if total else None, unit="f", desc="blur")
    idx = 0
    last_refresh = -10 ** 9
    while True:
        ok, frame = cap.read()
        if not ok or idx >= limit:
            break
        due = by_frame.get(idx, ())
        if due:
            entries = []
            for s in due:
                # pick this uid's extended interval containing s.start
                iv = None
                for a, b in uid_ivs.get(s.uid, ()):
                    if a <= s.start <= b:
                        iv = (a, b)
                        break
                if iv is None:
                    iv = hold_iv(s)
                entries.append([s, iv])
            # ONE shared seg pass for every segment born this frame (their
            # boxes share a refresh cadence below, so they also share masks)
            born: list[tuple] = []
            if masks_on and due:
                boxes = []
                for s, _iv in entries:
                    tbl = ema_tables.get(s.uid)
                    b = _interp_ema(tbl, idx) if tbl else _interp_box(s, idx)
                    boxes.append(pad_box(b, args.pad, W, H))
                assigned, forbidden = _person_masks(frame, boxes,
                                                    pad=args.pad)
                faces = _yunet_faces_cached(frame)
                unowned = []
                for f in faces:
                    fcx, fcy = (f[0] + f[2]) / 2.0, (f[1] + f[3]) / 2.0
                    in_core = False
                    for b in boxes:
                        # core of the UNPADDED box (padded ring excluded)
                        ux = b[2] / (1 + 2 * args.pad)
                        uy = b[3] / (1 + 2 * args.pad)
                        bx = b[0] + (b[2] - ux) / 2.0
                        by = b[1] + (b[3] - uy) / 2.0
                        mx, my = ux * 0.20, uy * 0.20
                        if bx + mx <= fcx <= bx + ux - mx and \
                                by + my <= fcy <= by + uy - my:
                            in_core = True
                            break
                    if not in_core:
                        unowned.append(f)
                for k in range(len(entries)):
                    born.append(
                        _clip_forbidden(_feather_mask(assigned.get(k)),
                                        forbidden) if assigned.get(k) is not None
                        else _box_mask(boxes[k], forbidden, W, H,
                                       face_rects=unowned))
            born_veto = _target_vetoes(frame, born, faces) if born else []
            for k, (s, iv) in enumerate(entries):
                running.append([s, iv, born[k] if born else None, idx,
                                (boxes[k][0] + boxes[k][2] / 2.0,
                                 boxes[k][1] + boxes[k][3] / 2.0)
                                if born else None,
                                bool(born_veto[k]) if born_veto else False])
        # drop expired
        running = [r for r in running if idx <= r[1][1]]
        if running and masks_on and idx - last_refresh >= MASK_EVERY:
            # ONE batched seg call refreshes ALL active segments' masks;
            # unassigned seg detections become forbidden rects (men) that
            # every mask and box fallback stays out of.
            boxes = []
            for r in running:
                s = r[0]
                tbl = ema_tables.get(s.uid)
                b = _interp_ema(tbl, idx) if tbl else _interp_box(s, idx)
                boxes.append(pad_box(b, args.pad, W, H))
            assigned, forbidden = _person_masks(frame, boxes, pad=args.pad)
            faces = _yunet_faces_cached(frame)
            unowned = []
            for f in faces:
                fcx, fcy = (f[0] + f[2]) / 2.0, (f[1] + f[3]) / 2.0
                in_core = False
                for b in boxes:
                    # core of the UNPADDED box (padded ring excluded)
                    ux = b[2] / (1 + 2 * args.pad)
                    uy = b[3] / (1 + 2 * args.pad)
                    bx = b[0] + (b[2] - ux) / 2.0
                    by = b[1] + (b[3] - uy) / 2.0
                    mx, my = ux * 0.20, uy * 0.20
                    if bx + mx <= fcx <= bx + ux - mx and \
                            by + my <= fcy <= by + uy - my:
                        in_core = True
                        break
                if not in_core:
                    unowned.append(f)
            for i, r in enumerate(running):
                r[2] = _clip_forbidden(_feather_mask(assigned.get(i)),
                                       forbidden) if assigned.get(i) is not None \
                    else _box_mask(boxes[i], forbidden, W, H,
                                   face_rects=unowned)
                # store the generation box CENTER for motion compensation:
                # between refreshes the mask travels with the person (box
                # center), never staying behind on a neighbor (dancers move
                # ~15 px/frame; a 6-frame-stale mask sat ~90 px off — on a
                # man's face — exactly the 'square blurs the man next to
                # her' complaint)
                r[4] = (boxes[i][0] + boxes[i][2] / 2.0,
                        boxes[i][1] + boxes[i][3] / 2.0)
            # TARGET CHECK: whoever's silhouette is about to be blurred must
            # not be a man (a man standing in front of / beside the woman
            # inside her box gets her mask assignment: Godfather 72-77 s,
            # 130 s). Vetoed until the next refresh (~0.25 s).
            vetoes = _target_vetoes(frame, [r[2] for r in running], faces)
            for r, v in zip(running, vetoes):
                # STICKY: once a man was seen in this blur's shape it stays
                # off for the rest of the segment (the silhouette score can
                # hover around the cut-off and flicker the blur back on)
                r[5] = bool(r[5] or v)
            last_refresh = idx
        ops: list = []
        for r in running:
            if len(r) > 5 and r[5]:
                n_vetoed += 1
                continue
            s, iv = r[0], r[1]
            a0, a1 = iv
            # ramp factor: fade over `ramp` frames at both ends of interval
            if idx < a0 + ramp:
                alpha = (idx - a0 + 1) / ramp
            elif idx > a1 - ramp:
                alpha = (a1 - idx + 1) / ramp
            else:
                alpha = 1.0
            alpha = float(min(1.0, max(0.0, alpha)))
            # box: EMA-smoothed timeline for this uid (stable, less flicker)
            tbl = ema_tables.get(s.uid)
            box = _interp_ema(tbl, idx) if tbl else _interp_box(s, idx)
            box = pad_box(box, args.pad, W, H)
            # motion-compensate the mask to the CURRENT box center
            use_mask = r[2]
            if use_mask is not None and len(r) > 4 and r[4] is not None:
                mx0, my0, mf = use_mask
                cur_cx = box[0] + box[2] / 2.0
                cur_cy = box[1] + box[3] / 2.0
                dx = int(round(cur_cx - r[4][0]))
                dy = int(round(cur_cy - r[4][1]))
                if dx or dy:
                    use_mask = (mx0 + dx, my0 + dy, mf)
            ops.append((box, alpha, use_mask))
            if r[2] is not None:
                n_masked += 1
            n_blur += 1
        pending.append(pool.submit(_composite, frame, ops))
        _drain(max_pending)
        idx += 1
        pbar.update(1)
    _drain(0)
    pool.shutdown()
    pbar.close()
    cap.release()
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg encoder exited {ret}")
    if masks_on:
        print(f"mask-gated person blurs: {n_masked}/{n_blur} "
              f"(rest rectangle fallback); target check vetoed "
              f"{n_vetoed} person-frames (man inside the blur shape)")
    return n_blur


def _by_uid(segments: list[Segment]) -> dict[int, list[Segment]]:
    out: dict[int, list[Segment]] = {}
    for s in segments:
        out.setdefault(s.uid, []).append(s)
    return out


def _ema_tables(segments: list[Segment], fps: float,
                sample_step: float = 0.04) -> dict[int, list[tuple[int, Box]]]:
    """Per-uid EMA-smoothed box timeline: sample every `sample_step` s across
    the uid's full span, EMA the boxes, store (frame_idx, box) points."""
    tables: dict[int, list[tuple[int, Box]]] = {}
    for uid, segs in _by_uid(segments).items():
        segs = sorted(segs, key=lambda s: s.start)
        start = segs[0].start
        end = max(s.end for s in segs)
        step = max(1, int(round(sample_step * fps)))
        pts: list[tuple[int, Box]] = []
        ema: Box | None = None
        a_f = BLUR_EMA_ALPHA
        for f in range(start, end + 1, step):
            # box at f: raw interp inside the owning segment
            box = None
            for s in segs:
                if s.start <= f <= s.end + step:
                    box = _interp_box(s, min(f, s.end))
                    break
            if box is None:
                box = pts[-1][1] if pts else segs[0].box0
            if ema is None:
                ema = box
            else:
                ema = tuple(a_f * box[i] + (1.0 - a_f) * ema[i]
                            for i in range(4))
            pts.append((f, tuple(float(v) for v in ema)))
        if pts:
            tables[uid] = pts
    return tables


def _interp_ema(tbl: list[tuple[int, Box]] | None, idx: int) -> Box | None:
    if not tbl:
        return None
    if idx <= tbl[0][0]:
        return tbl[0][1]
    if idx >= tbl[-1][0]:
        return tbl[-1][1]
    lo, hi = 0, len(tbl) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if tbl[mid][0] < idx:
            lo = mid + 1
        else:
            hi = mid
    f1, b1 = tbl[lo]
    f0, b0 = tbl[lo - 1]
    t = 0.0 if f1 == f0 else (idx - f0) / (f1 - f0)
    return tuple(float(np.interp(t, [0, 1], [b0[i], b1[i]])) for i in range(4))


def _interp_box(s: Segment, idx: int) -> Box:
    if s.end <= s.start:
        return s.box0
    t = (idx - s.start) / (s.end - s.start)
    t = min(1.0, max(0.0, t))
    return tuple(float(np.interp(t, [0, 1], [s.box0[i], s.box1[i]]))
                 for i in range(4))


# --------------------------------------------------------------------------- main

def _record_blur_plan(audit_out: Path, segments, focus_segs, cleanup_dec,
                      fps: float) -> None:
    """Write the FINAL blur segment list (what pass 2 will draw) into the
    audit, each with its source, so every blurred pixel is traceable:
    detect (cleanup-kept), recall/salvage (uid >= 10M), focus (crowd)."""
    fset = {id(s) for s in focus_segs}
    rows = []
    for s in sorted(segments, key=lambda x: x.start):
        if id(s) in fset:
            src = "focus"
        elif s.uid >= 10_000_000:
            src = "recall/salvage"
        else:
            src = "detect"
        rows.append({"uid": s.uid, "source": src,
                     "sec": [round(s.start / fps, 2), round(s.end / fps, 2)],
                     "frames": [s.start, s.end],
                     "box0": [round(v, 1) for v in s.box0],
                     "box1": [round(v, 1) for v in s.box1],
                     "cleanup": cleanup_dec.get(str(s.uid))})
    try:
        doc = json.loads(audit_out.read_text(encoding="utf-8")) \
            if audit_out.is_file() else {}
        doc["blur_segments"] = rows
        audit_out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    except Exception as e:
        print(f"blur plan not recorded ({type(e).__name__}: {e})")


def _resolve_detect_workers(spec: str | None) -> list[str]:
    """'auto' -> ['gpu', 'cpu'] when OpenVINO sees a GPU (Iris Xe and CPU
    detect in parallel), else a single in-process pass."""
    spec = (spec or "auto").strip().lower()
    if spec in ("1", "single", "none", ""):
        return ["auto"]
    if spec == "auto":
        if os.environ.get("HALAL_ACCEL", "auto").lower() == "off":
            return ["off"]
        import ov_accel
        if ov_accel.torch_device() is not None:
            return ["auto"]              # one CUDA/MPS process is fastest
        dev = ov_accel.ov_device()
        return ["gpu", "cpu"] if dev and dev.startswith("GPU") else ["auto"]
    return [d.strip() for d in spec.split(",") if d.strip()]


def _detect_fingerprint(src: Path, args) -> dict:
    """Everything the detect pass output depends on (checkpoint validity)."""
    st = src.stat()
    keys = ("schedule", "style", "conf", "imgsz", "yolo_weights",
            "gender_threshold", "gender_mode", "detect_every", "max_seconds",
            "anime_body_width_scale", "anime_body_height_scale")
    return {"src": str(src.resolve()), "size": st.st_size,
            "mtime": int(st.st_mtime),
            **{k: getattr(args, k, None) for k in keys}}


def _seg_to_json(s: Segment) -> dict:
    return {"uid": s.uid, "start": s.start, "end": s.end,
            "box0": list(s.box0), "box1": list(s.box1), "conf": s.conf,
            "scene": s.scene}


def _seg_from_json(d: dict) -> Segment:
    return Segment(int(d["uid"]), int(d["start"]), int(d["end"]),
                   tuple(d["box0"]), tuple(d["box1"]), float(d["conf"]),
                   scene=int(d.get("scene", -1)))


def _save_detect_checkpoint(path: Path, fp: dict, segments, candidates) -> None:
    """Detect is the slowest stage (hours on a film): persist its output so
    a crash in cleanup/recall/blur can resume with --reuse-detect."""
    try:
        doc = {"fingerprint": fp,
               "segments": [_seg_to_json(s) for s in segments],
               "candidates": [_seg_to_json(s) for s in candidates]}
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        os.replace(tmp, path)
        print(f"Detect checkpoint: {path}")
    except Exception as e:
        print(f"detect checkpoint not saved ({type(e).__name__}: {e})")


def _load_detect_checkpoint(path: Path, fp: dict):
    if not path.is_file():
        print("--reuse-detect: no checkpoint yet, running detection")
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if doc.get("fingerprint") != fp:
        print("--reuse-detect: checkpoint is for a different input/settings "
              "-> running detection")
        return None
    import sparse_detect
    sparse_detect._LAST_BEHIND_CANDIDATES = [
        _seg_from_json(d) for d in doc.get("candidates", [])]
    segs = [_seg_from_json(d) for d in doc.get("segments", [])]
    print(f"--reuse-detect: loaded {len(segs)} segments from {path.name} "
          f"(detection skipped)")
    return segs


def _source_checks(v: dict, fps: float) -> list[str]:
    """Warn about sources this pipeline cannot reproduce faithfully and
    return encoder colour-tag args matching the source.

    * HDR (PQ / HLG) or >8-bit video: frames pass through 8-bit BGR with no
      tone mapping -> washed-out SDR output.
    * Variable frame rate: frames are re-timed at a constant rate -> audio
      drift. Convert to CFR first (ffmpeg -vsync cfr / -fps_mode cfr).
    """
    pix = str(v.get("pix_fmt", ""))
    trc = str(v.get("color_transfer", ""))
    if trc in ("smpte2084", "arib-std-b67") or any(
            t in pix for t in ("10le", "10be", "12le", "12be", "p010")):
        print("!" * 70)
        print(f"WARNING: HDR / high-bit-depth source (pix_fmt={pix}, "
              f"transfer={trc or '?'}). Output is 8-bit SDR WITHOUT tone "
              f"mapping - colours will look wrong. Tone-map to SDR first.")
        print("!" * 70)
    avg = parse_fps(v.get("avg_frame_rate", "0/1") or "0/1")
    if avg > 0 and abs(avg - fps) / fps > 0.005:
        print("!" * 70)
        print(f"WARNING: variable frame rate (r_frame_rate {fps:.3f} vs "
              f"average {avg:.3f}). Frames are re-timed at a constant rate, "
              f"so audio can drift. Convert to constant frame rate first.")
        print("!" * 70)
    # source colour tags -> `setparams` options, applied AFTER the RGB->YUV
    # conversion so they label the output without changing how it is
    # converted (ffmpeg's encoder-level -colorspace flags leak into format
    # negotiation and re-convert with the wrong matrix: measured -2.8 luma)
    out: list[str] = []
    if trc not in ("smpte2084", "arib-std-b67"):
        for key, opt in (("color_space", "colorspace"),
                         ("color_primaries", "color_primaries"),
                         ("color_transfer", "color_trc")):
            val = v.get(key)
            if val and val not in ("unknown", "reserved", "gbr"):
                out.append(f"{opt}={val}")
    out.append("range=tv")
    return out


def parse_fps(r: str) -> float:
    try:
        fr = Fraction(r)
        return float(fr.numerator) / float(fr.denominator)
    except Exception:
        return 25.0


def main() -> int:
    from common import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description="Halal Cut video blur stage")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audit-json", default=None,
                    help="path for the per-track audit JSON (default <output>.audit.json)")
    ap.add_argument("--detect-every", type=int, default=1)
    ap.add_argument("--schedule", choices=["sparse", "dense"], default="sparse",
                    help="sparse = scene-cut + 2s empty skip + box reuse (default); "
                         "dense = legacy every-Nth-frame (slow)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--blur-strength", type=int, default=DEFAULT_BLUR_STRENGTH,
                    help="gauss kernel size (odd) / pixel block divisor base; "
                         f"default {DEFAULT_BLUR_STRENGTH} (strong)")
    ap.add_argument("--blur-mode", choices=["gauss", "pixel"], default="gauss")
    ap.add_argument("--pad", type=float, default=None,
                    help="blur box padding fraction (default 0.06, was 0.10)")
    ap.add_argument("--focus-mode", choices=["auto", "on", "off"], default="off",
                    help="auto = blur ALL non-principal people in crowd "
                         "windows (>= %d simultaneous blur tracks); on/off "
                         "force it. Wholesale coverage kills flicker of "
                         "briefly-detected background women." % FOCUS_MIN_UIDS)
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
    ap.add_argument("--anime-body-fusion", action="store_true",
                    help="anime: fuse face gender with body signals (long-hair "
                         "heuristic + danbooru tagger when available); recovers "
                         "tiny/androgynous faces, man-veto preserved")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--yolo-weights", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--encoder", choices=["auto", "x265", *HW_ENCODERS],
                    default="auto",
                    help="auto = first working hardware HEVC encoder "
                         "(NVENC / Quick Sync / AMF / VideoToolbox), else "
                         "libx265; or force one")
    ap.add_argument("--crf", type=int, default=26, help="encoder quality (x265 CRF / qsv global_quality)")
    ap.add_argument("--preset", default="veryfast", help="libx265 preset when x265 is used")
    ap.add_argument("--cleanup", dest="cleanup", action="store_true", default=True,
                    help="after detect, reconfirm Woman on each blur crop (default)")
    ap.add_argument("--no-cleanup", dest="cleanup", action="store_false",
                    help="skip post-detect cleanup pass")
    ap.add_argument("--behind-recall", dest="behind_recall",
                    action="store_true", default=False,
                    help="[RETIRED] blur large FG person seen from behind. "
                         "OFF by default since user round 3: 'no need to blur "
                         "the back of the head of women' (this pass caused "
                         "~100 of the 483 blurs, mostly overblur)")
    ap.add_argument("--no-behind-recall", dest="behind_recall",
                    action="store_false", help="(no-op: behind-recall is off by default)")
    ap.add_argument("--front-recall", dest="front_recall",
                    action="store_true", default=True,
                    help="blur FRONT-facing women whose faces the face "
                         "detector missed (default on; back-of-head persons "
                         "are skipped — user round 3: 'blur ALL women in "
                         "the FRONT of the scene')")
    ap.add_argument("--no-front-recall", dest="front_recall",
                    action="store_false", help="disable front-woman recall")
    ap.add_argument("--person-masks", dest="person_masks",
                    action="store_true", default=True,
                    help="mask-gated blur: blur only the person's silhouette "
                         "so adjacent men stay clean (default on; YOLO-seg)")
    ap.add_argument("--no-person-masks", dest="person_masks",
                    action="store_false",
                    help="plain rectangle blur (old behavior)")
    ap.add_argument("--detect-workers", default="auto",
                    help="parallel detection devices, comma list of gpu/cpu "
                         "(one worker process each), e.g. 'gpu,cpu' = Iris Xe "
                         "and CPU together; '1' = single in-process pass; "
                         "auto = gpu,cpu when an Intel GPU is present")
    ap.add_argument("--no-man-guard", dest="man_guard", action="store_false",
                    default=True,
                    help="skip the final man guard (NOT recommended): every "
                         "blur segment is re-checked every 0.5 s and cut "
                         "wherever a man is seen in its box")
    ap.add_argument("--plan-only", action="store_true",
                    help="run every decision stage, write the final blur "
                         "segments to the audit, skip the blur/encode pass")
    ap.add_argument("--detect-only", action="store_true",
                    help="stop after the detect pass (benchmarking)")
    ap.add_argument("--reuse-detect", action="store_true",
                    help="resume: reuse the detect-pass checkpoint "
                         "(<audit>.detect.json) when input+settings match")
    args = ap.parse_args()
    if args.pad is None:
        args.pad = 0.06   # was 0.10; user round 3: tighten blur boxes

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
    args.fps_rational = v.get("r_frame_rate") or f"{fps:.6f}"
    args.color_args = _source_checks(v, fps)
    import ov_accel
    print(f"Model acceleration: {ov_accel.describe()}")

    # offline scene-boundary authority (scene_cuts.py): hard cuts + soft
    # dissolves from ffmpeg scene scores; every stage clamps to this list
    bounds = scene_bounds(src, fps, total)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open input")

    print("Pass 1/2: person detection + gender voting")
    import time
    t0 = time.time()
    import sparse_detect
    ckpt = audit_out.with_suffix(".detect.json")
    fingerprint = _detect_fingerprint(src, args)
    segments = None
    if args.reuse_detect:
        segments = _load_detect_checkpoint(ckpt, fingerprint)
    devices = _resolve_detect_workers(args.detect_workers)
    if segments is None:
        if args.schedule == "sparse" and len(devices) > 1:
            from detect_workers import run_parallel_detect
            segments, _cands = run_parallel_detect(
                src, args, audit_out, bounds, fps, total, devices)
        elif args.schedule == "sparse":
            sparse_detect.set_scene_bounds(bounds)
            segments = sparse_detect.detect_pass_sparse(cap, total, fps, args, audit_out)
        else:
            print("DENSE schedule (legacy, slow) — prefer --schedule sparse")
            segments = detect_pass(cap, total, fps, args, audit_out)
        _save_detect_checkpoint(ckpt, fingerprint, segments,
                                sparse_detect.get_behind_candidates())
    t1 = time.time()
    cap.release()
    if args.detect_only:
        print(f"--detect-only: detect pass {t1 - t0:.0f}s, "
              f"{len(segments)} segments")
        return 0
    all_segments = list(segments)   # pre-cleanup (front-recall needs boxes)
    print(f"Decided blur segments: {len(segments)} (detect pass: {t1 - t0:.0f}s)")

    if args.cleanup and segments and args.gender_mode == "auto":
        print("Pass 1b: cleanup reconfirm (drop uncertain / Man / junk boxes)")
        import json as _json
        from cleanup_blur import cleanup_segments
        tracks = None
        if audit_out.is_file():
            try:
                doc = _json.loads(audit_out.read_text(encoding="utf-8"))
                tracks = doc.get("tracks")
            except Exception:
                doc = None
                tracks = None
        else:
            doc = None
        t_c0 = time.time()
        segments, cstats = cleanup_segments(
            src, segments,
            gender_threshold=args.gender_threshold,
            style=args.style,
            audit_tracks=tracks,
        )
        t_c1 = time.time()
        print(f"Cleanup kept {cstats.get('kept_segments', 0)} segments "
              f"in {t_c1 - t_c0:.0f}s")
        cleanup_decisions = cstats.get("decisions", {})
        if doc is not None:
            doc["cleanup"] = {k: v for k, v in cstats.items() if k != "decisions"}
            doc["cleanup"]["decisions_sample"] = dict(
                list(cleanup_decisions.items())[:120])
            audit_out.write_text(_json.dumps(doc, indent=2), encoding="utf-8")
    else:
        cleanup_decisions = {}

    if args.behind_recall and args.gender_mode == "auto":
        # RETIRED default (user round 3: back-of-head women should NOT be
        # blurred). Only reachable with explicit --behind-recall.
        print("Pass 1c: behind/appearance recall (explicit opt-in)")
        from behind_recall import behind_recall_segments, patch_audit
        from sparse_detect import get_behind_candidates
        candidates = get_behind_candidates()
        print(f"  behind-candidates recorded by detect: {len(candidates)}")
        t_b0 = time.time()
        segments, _nu, bstats = behind_recall_segments(
            src, segments, candidates, W, H, fps, 10_000_000)
        patch_audit(audit_out, bstats)
        print(f"Behind recall: {bstats['groups']} groups -> "
              f"{bstats['female']} blurred, {bstats['male']} male-skip, "
              f"{bstats['uncertain']} ambiguous-skip "
              f"({time.time() - t_b0:.0f}s)")

    if args.front_recall and args.gender_mode == "auto" and not args.behind_recall:
        print("Pass 1c: front-woman recall (front-facing, face missed; "
              "back-of-head skipped per user round 3)")
        from front_recall import front_recall_segments, patch_audit
        from sparse_detect import get_behind_candidates
        candidates = get_behind_candidates()
        print(f"  FG no-confirm candidates recorded by detect: {len(candidates)}")
        t_f0 = time.time()
        segments, _nu, fstats = front_recall_segments(
            src, segments, candidates, W, H, fps, 10_000_000, bounds=bounds)
        patch_audit(audit_out, fstats)
        print(f"Front recall: {fstats['groups']} groups -> "
              f"{fstats['female_front']} front-woman blurred, "
              f"{fstats['male']} male-skip, {fstats['behind_skipped']} "
              f"back-of-head-skip, {fstats['uncertain']} ambiguous-skip "
              f"({time.time() - t_f0:.0f}s)")

        # salvage: cleanup-dropped segments get a deepface second opinion
        # (single-frame rechecks were killing real Woman tracks -> frames
        # 100/150 flipped between runs)
        # A track cleanup dropped because it SAW A MAN is never salvaged:
        # salvage only rescues uncertain/no-face rechecks, it must not
        # overrule a Man verdict (men are never blurred).
        man_dropped = {int(k) for k, v in cleanup_decisions.items()
                       if "(Man" in str(v)}
        kept_now = {x.uid for x in segments}
        dropped = [s for s in all_segments
                   if s.uid not in kept_now
                   and s.uid not in man_dropped
                   and s.uid < 10_000_000]
        if man_dropped:
            print(f"Salvage: {len(man_dropped)} Man-dropped track(s) "
                  f"excluded from second opinion")
        if dropped:
            from front_recall import salvage_dropped
            t_s0 = time.time()
            salv, _nu2, sres = salvage_dropped(
                src, dropped, W, H, fps, _nu, bounds=bounds,
                already_added=segments)
            if salv:
                have = {x.uid for x in segments}
                segments = segments + [s for s in salv
                                       if s.uid not in have]
            fstats["salvage"] = {
                "dropped_reviewed": len(dropped),
                "salvaged": len(salv),
                "results": sres,
            }
            patch_audit(audit_out, fstats)
            print(f"Salvage: {len(dropped)} cleanup-dropped reviewed -> "
                  f"{len(salv)} restored ({time.time() - t_s0:.0f}s)")

    if segments or args.gender_mode != "none":
        print("Pass 2/2: blur + encode")
        fsegs: list = []
        if args.focus_mode != "off" and segments:
            print("WARNING: focus mode freezes blur boxes for ~3 s in crowd "
                  "windows; a man who moves into a frozen box gets blurred "
                  "(Godfather 101 s). Off by default.")
            from video_blur import build_focus_additions
            fsegs, frep = build_focus_additions(segments, fps, bounds=bounds)
            if fsegs:
                print(f"Focus mode ({args.focus_mode}): {len(frep)} crowd "
                      f"window(s), wholesale-covering {len(fsegs)} extra "
                      f"track-segment(s); principals kept per window.")
                segments = segments + fsegs
                if audit_out.is_file():
                    try:
                        doc = json.loads(audit_out.read_text(encoding="utf-8"))
                        doc["focus_mode"] = {"mode": args.focus_mode,
                                             "windows": frep}
                        audit_out.write_text(
                            json.dumps(doc, indent=2), encoding="utf-8")
                    except Exception:
                        pass
            else:
                print("Focus mode: no crowd windows met the threshold "
                      f"(>= {FOCUS_MIN_UIDS} simultaneous blur tracks) - "
                      "no wholesale coverage added.")
        if args.man_guard and args.gender_mode == "auto" and segments:
            from man_guard import guard_segments
            t_g0 = time.time()
            fset = {id(x) for x in fsegs}
            src_of = {}
            for x in segments:
                src_of[id(x)] = "focus" if id(x) in fset else None
            guarded, gstats = guard_segments(
                src, segments, fps, total, bounds, BLUR_HOLD_SEC, args.pad)
            # keep focus labelling for the audit (guard returns copies)
            fsegs = [g for g in guarded
                     if g.uid in {x.uid for x in fsegs} and g.scene in
                     {x.scene for x in fsegs}] if fsegs else []
            segments = guarded
            print(f"Man guard: {gstats['samples']} samples, "
                  f"{gstats['man_samples']} man sightings "
                  f"({gstats['man_by_face']} face, {gstats['man_by_body']} "
                  f"body, {gstats['man_by_shape']} blur-shape) -> "
                  f"{gstats['segments_trimmed']} segments trimmed, "
                  f"{gstats['segments_removed']} removed "
                  f"({time.time() - t_g0:.0f}s)")
            try:
                doc = json.loads(audit_out.read_text(encoding="utf-8"))
                doc["man_guard"] = gstats
                audit_out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            except Exception:
                pass
        _record_blur_plan(audit_out, segments, fsegs, cleanup_decisions, fps)
        if args.plan_only:
            print(f"--plan-only: {len(segments)} blur segments written to "
                  f"the audit (blur_segments); no video encoded")
            return 0
        n = blur_pass(src, dst, segments, args, W, H, fps, total, bounds=bounds)
        print(f"Person-frame blurs applied: {n}")
    else:
        print("No blur segments -> straight re-encode")
        blur_pass(src, dst, [], args, W, H, fps, total, bounds=bounds)
    print(f"Wrote {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
