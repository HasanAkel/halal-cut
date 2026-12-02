"""Prototype: composite modest hijab/abaya overlay instead of Gaussian blur.

Local-only demo (no paid APIs). Approach:
  1. YOLO person box (from audit blur track / live detect)
  2. Optional YOLO-seg person mask when weights available; else soft ellipse
     over upper body + head region of the box
  3. Procedural hijab (head covering) + abaya (body drape) sprites, color-
     matched lightly to scene, warped to the box and alpha-blended

Quality limits (honest):
  - Side profiles / turned heads → hijab silhouette wrong
  - Crowds / occlusion → wrong person or double-layer
  - Fast motion / cloth physics → flat 2D sticker look
  - Skin tone / hair peeking at edges without accurate face-parsing

Production would need: face/hair parsing (or SAM), garment UV warp /
ControlNet inpaint, temporal consistency. This file is a feasibility demo.

Usage:
  python hijab_overlay.py --input output/work/Godfather_wedding180.mp4 \\
    --audit output/Godfather_wedding_fg.halal.audit.json \\
    --out-dir output/review/hijab_demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import ffmpeg, run
from video_blur import GenderClassifier, PersonDetector, pad_box


def _make_hijab_sprite(w: int, h: int, color_bgr: tuple[int, int, int]) -> np.ndarray:
    """RGBA sprite: hijab over head + abaya over torso. Procedural, local."""
    rgba = np.zeros((h, w, 4), np.uint8)
    cx = w // 2
    # Abaya body (trapezoid / rounded rect)
    body_top = int(0.28 * h)
    pts = np.array([
        [int(0.18 * w), body_top],
        [int(0.82 * w), body_top],
        [int(0.92 * w), int(0.98 * h)],
        [int(0.08 * w), int(0.98 * h)],
    ], np.int32)
    body = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(body, pts, 255)
    # Hijab hood (ellipse over head + side panels)
    head = np.zeros((h, w), np.uint8)
    cv2.ellipse(head, (cx, int(0.22 * h)), (int(0.38 * w), int(0.28 * h)),
                0, 0, 360, 255, -1)
    # face oval cutout (leave face visible — modest cover around, not niqab)
    face = np.zeros((h, w), np.uint8)
    cv2.ellipse(face, (cx, int(0.24 * h)), (int(0.18 * w), int(0.20 * h)),
                0, 0, 360, 255, -1)
    hijab = cv2.bitwise_and(head, cv2.bitwise_not(face))
    # soft neck/shoulder drape connecting hood to abaya
    drape = np.zeros((h, w), np.uint8)
    cv2.ellipse(drape, (cx, int(0.40 * h)), (int(0.42 * w), int(0.18 * h)),
                0, 0, 360, 255, -1)
    mask = cv2.bitwise_or(body, cv2.bitwise_or(hijab, drape))
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.0, w * 0.015))
    for c in range(3):
        rgba[:, :, c] = color_bgr[c]
    rgba[:, :, 3] = mask
    # slight fold shading
    shade = np.linspace(0.85, 1.05, w, dtype=np.float32)
    rgba[:, :, :3] = np.clip(
        rgba[:, :, :3].astype(np.float32) * shade[None, :, None], 0, 255
    ).astype(np.uint8)
    return rgba


def _scene_color(frame: np.ndarray, box) -> tuple[int, int, int]:
    """Pick a dark modest tone biased by local scene brightness."""
    x, y, w, h = (int(v) for v in box)
    H, W = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return (40, 35, 55)  # deep burgundy/navy-ish BGR
    mean = crop.reshape(-1, 3).mean(axis=0)
    # darken toward modest garment palette
    base = np.array([55, 40, 70], dtype=np.float32)  # deep mauve
    blend = 0.35 * mean + 0.65 * base
    blend = np.clip(blend * 0.55, 20, 120)
    return tuple(int(v) for v in blend)


def _soft_person_mask(h: int, w: int) -> np.ndarray:
    """Fallback mask when no segmentation model: head+torso ellipse."""
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (w // 2, int(0.45 * h)), (int(0.42 * w), int(0.48 * h)),
                0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), sigmaX=max(1.0, w * 0.04))
    return m


def _try_seg_mask(frame: np.ndarray, box, seg_model) -> np.ndarray | None:
    if seg_model is None:
        return None
    try:
        H, W = frame.shape[:2]
        x, y, w, h = (int(v) for v in box)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        res = seg_model.predict(frame, verbose=False, conf=0.25, classes=[0])
        if not res or res[0].masks is None:
            return None
        masks = res[0].masks.data.cpu().numpy()
        best, best_ov = None, 0.0
        for m in masks:
            mh, mw = m.shape[:2]
            m_full = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
            region = m_full[y0:y1, x0:x1]
            ov = float(region.mean()) if region.size else 0.0
            if ov > best_ov:
                best_ov, best = ov, m_full[y0:y1, x0:x1]
        if best is None or best_ov < 0.05:
            return None
        return np.clip(best.astype(np.float32), 0, 1)
    except Exception:
        return None


def composite_hijab(frame: np.ndarray, box, seg_model=None,
                    opacity: float = 0.92) -> np.ndarray:
    """Alpha-composite procedural hijab/abaya onto person box in-place copy."""
    out = frame.copy()
    H, W = out.shape[:2]
    x, y, w, h = (int(v) for v in box)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + max(8, w)), min(H, y + max(8, h))
    bw, bh = x1 - x0, y1 - y0
    if bw < 16 or bh < 16:
        return out
    color = _scene_color(out, (x0, y0, bw, bh))
    sprite = _make_hijab_sprite(bw, bh, color)
    person = _try_seg_mask(out, (x0, y0, bw, bh), seg_model)
    if person is None or person.shape[:2] != (bh, bw):
        person = _soft_person_mask(bh, bw)
    else:
        person = cv2.resize(person, (bw, bh), interpolation=cv2.INTER_LINEAR)
    alpha = (sprite[:, :, 3].astype(np.float32) / 255.0) * person * opacity
    alpha = alpha[..., None]
    region = out[y0:y1, x0:x1].astype(np.float32)
    sp = sprite[:, :, :3].astype(np.float32)
    blended = sp * alpha + region * (1.0 - alpha)
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def blur_box_region(frame: np.ndarray, box, strength: int = 41) -> np.ndarray:
    out = frame.copy()
    H, W = out.shape[:2]
    x, y, w, h = pad_box(box, 0.10, W, H)
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(W, int(x + w)), min(H, int(y + h))
    roi = out[y0:y1, x0:x1]
    if roi.size == 0:
        return out
    k = strength if strength % 2 == 1 else strength + 1
    out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def _load_seg_model():
    try:
        from ultralytics import YOLO
        # downloads once if missing; person class in COCO seg
        return YOLO("yolo11n-seg.pt")
    except Exception as e:
        print(f"YOLO-seg unavailable ({e}); using soft ellipse masks")
        return None


def demo_stills(src: Path, out_dir: Path, frames: list[int],
                gender_thr: float = 0.80) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = PersonDetector("yolo11s.pt", 0.35, 640)
    clf = GenderClassifier(gender_thr)
    seg = _load_seg_model()
    written = []
    for fi in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        dets = det.detect(frame)
        women = []
        for box, conf in dets:
            area = (box[2] * box[3]) / float(W * H)
            if area < 0.015:
                continue
            crop = clf.person_crop(frame, box)
            label, gconf = clf.classify(crop)
            if label == "Woman" and gconf >= gender_thr:
                women.append((box, gconf))
        women = sorted(women, key=lambda b: b[0][2] * b[0][3], reverse=True)[:3]
        orig = frame.copy()
        blurred = frame.copy()
        hijabed = frame.copy()
        for box, _ in women:
            blurred = blur_box_region(blurred, box)
            hijabed = composite_hijab(hijabed, box, seg)
        # side-by-side contact: orig | blur | hijab
        scale = 480 / max(W, 1)
        def rs(im):
            return cv2.resize(im, (int(W * scale), int(H * scale)))
        row = np.hstack([rs(orig), rs(blurred), rs(hijabed)])
        # labels
        for i, name in enumerate(["original", "gauss blur", "hijab/abaya"]):
            x = i * row.shape[1] // 3 + 8
            cv2.putText(row, name, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (240, 240, 240), 2, cv2.LINE_AA)
        path = out_dir / f"compare_{fi:05d}.jpg"
        cv2.imwrite(str(path), row, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        written.append(path)
        # also save hijab-only frame
        hp = out_dir / f"hijab_{fi:05d}.jpg"
        cv2.imwrite(str(hp), hijabed, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"  frame {fi}: {len(women)} women -> {path.name}")
    cap.release()
    return written


def demo_clip(src: Path, out_dir: Path, start_f: int, n_frames: int,
              gender_thr: float = 0.80) -> Path | None:
    """Short mp4 with hijab overlay on FG women."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "hijab_clip_raw.avi"
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = PersonDetector("yolo11s.pt", 0.35, 640)
    clf = GenderClassifier(gender_thr)
    seg = _load_seg_model()
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(str(raw), fourcc, fps, (W, H))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    # lock boxes every ~0.5s
    locked: list = []
    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if i % max(1, int(fps * 0.5)) == 0 or not locked:
            locked = []
            dets = det.detect(frame)
            for box, conf in dets:
                area = (box[2] * box[3]) / float(W * H)
                if area < 0.015:
                    continue
                label, gconf = clf.classify(clf.person_crop(frame, box))
                if label == "Woman" and gconf >= gender_thr:
                    locked.append(box)
            locked = sorted(locked, key=lambda b: b[2] * b[3], reverse=True)[:3]
        out = frame
        for box in locked:
            out = composite_hijab(out, box, seg)
        writer.write(out)
    writer.release()
    cap.release()
    h264 = out_dir / "hijab_demo.h264.mp4"
    if raw.is_file() and raw.stat().st_size > 0:
        run([str(ffmpeg()), "-y", "-v", "error", "-i", str(raw),
             "-c:v", "libx264", "-preset", "fast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-an", str(h264)])
        raw.unlink(missing_ok=True)
        print(f"Wrote {h264}")
        return h264
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", default="output/review/hijab_demo")
    ap.add_argument("--frames", default="100,103,150,200")
    ap.add_argument("--clip-start", type=int, default=90)
    ap.add_argument("--clip-frames", type=int, default=72)  # ~3s @24fps
    ap.add_argument("--gender-threshold", type=float, default=0.80)
    ap.add_argument("--skip-clip", action="store_true")
    args = ap.parse_args()

    src = Path(args.input)
    out_dir = Path(args.out_dir)
    frames = [int(x) for x in args.frames.split(",") if x.strip()]
    print("Generating hijab vs blur stills...")
    demo_stills(src, out_dir, frames, args.gender_threshold)
    if not args.skip_clip:
        print("Generating short hijab demo clip...")
        demo_clip(src, out_dir, args.clip_start, args.clip_frames,
                  args.gender_threshold)
    # feasibility note
    note = out_dir / "FEASIBILITY.md"
    note.write_text(
        "# Hijab/abaya overlay — feasibility\n\n"
        "## Verdict\n"
        "**Demo-feasible locally; not production-ready.** A procedural 2D "
        "sprite warped to the person box (optional YOLO-seg mask) produces a "
        "readable modest-clothing alternative to blur on frontal FG women, but "
        "fails on profiles, crowds, motion, and hair/face boundaries.\n\n"
        "## Approach used here\n"
        "- YOLO person detect + YuNet/DeepFace Woman gate (men never overlaid)\n"
        "- YOLO11n-seg person mask when available; else soft ellipse\n"
        "- Procedural hijab+abaya RGBA sprite, scene-tinted, alpha composite\n"
        "- No paid APIs; models are local ultralytics weights\n\n"
        "## Cost vs blur\n"
        "- Blur: ~cheap Gaussian on ROI during encode\n"
        "- This demo: +1 YOLO-seg pass / sample + sprite warp (~1.2–2× detect cost)\n"
        "- Production (SAM / face-parse / ControlNet inpaint): much slower; "
        "GPU strongly recommended; paid APIs optional ($/min video)\n\n"
        "## Failure modes\n"
        "- Side profile / turned head\n"
        "- Overlapping people / crowd\n"
        "- Fast motion (sticker lag)\n"
        "- Wrong garment scale on sitting / cropped subjects\n",
        encoding="utf-8",
    )
    print(f"Wrote {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
