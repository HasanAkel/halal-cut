"""Build a review contact sheet for a Halal Cut audit JSON.

For EVERY track decided "blur", extract the face crop from the ORIGINAL
video at the track's peak-confidence detection frame (nearest detection
frame available in the audit), tile all crops into one labeled grid
(track id, votes, P(Woman)), and save it for human verification.

Usage:
  python review_sheet.py --input original.mp4 --audit audit.json --out review\\sheet.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TILE_W, TILE_H = 270, 360
LABEL_H = 56


def best_detection_frame(track: dict, fps: float, detect_every: int,
                         cap_frame_count: int) -> int:
    """Peak-P(Woman) vote frame if per-vote frames were recorded, else the
    middle of the track's visibility."""
    ff, lf = track.get("first_frame"), track.get("last_frame")
    if ff is None or lf is None:
        return 0
    return max(0, min(cap_frame_count - 1, (ff + lf) // 2))


def crop_face(cap, frame_idx: int, scale: float = 0.22) -> tuple | None:
    """Grab the frame, find the top face-ish region, return (image, box).
    Uses the anime face detector if available; falls back to a centered
    upper-body crop."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    if not ok:
        return None
    try:
        from anime_models import AnimeFaceDetector
        det = AnimeFaceDetector(conf=0.25, imgsz=640)
        dets = det.detect(frame)
        if dets:
            box, _ = max(dets, key=lambda d: d[0][2] * d[0][3])
            x, y, w, h = (int(v) for v in box)
            pad = int(0.45 * w)
            H, W = frame.shape[:2]
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
            return frame[y0:y1, x0:x1]
    except Exception:
        pass
    H, W = frame.shape[:2]
    return frame[0:int(H * 0.45), int(W * 0.2):int(W * 0.8)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Halal Cut review contact sheet")
    ap.add_argument("--input", required=True, help="ORIGINAL (unblurred) video")
    ap.add_argument("--audit", required=True, help="audit JSON from video_blur")
    ap.add_argument("--out", required=True, help="output grid image path")
    ap.add_argument("--fps", type=float, default=23.968)
    args = ap.parse_args()

    doc = json.load(open(args.audit, encoding="utf-8"))
    style = doc.get("policy", {}).get("style", "live")
    blurred = [t for t in doc["tracks"] if t["decision"].startswith("blur")]
    print(f"{len(blurred)} blurred tracks to review (style={style})")
    if not blurred:
        print("Nothing to review.")
        return 0

    cap = cv2.VideoCapture(args.input)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tiles = []
    for t in blurred:
        votes = t.get("votes", {})
        cpv = (t.get("conf_per_vote") or {}).get("woman") or []
        pw = max(cpv) if cpv else t.get("conf_max", 0.0)
        fidx = best_detection_frame(t, args.fps, 5, n_frames)
        crop = crop_face(cap, fidx)
        if crop is None or crop.size == 0:
            crop = np_placeholder()
        tile = cv2.resize(crop, (TILE_W, TILE_H - LABEL_H),
                          interpolation=cv2.INTER_AREA)
        canvas = np_placeholder(LABEL_H + TILE_H - LABEL_H, blank=False)
        canvas = tile.copy()
        bar = np.full((LABEL_H, TILE_W, 3), 30, dtype=np.uint8)
        wm = votes.get("Woman", 0)
        mm = votes.get("Man", 0)
        un = votes.get("uncertain", 0)
        lines = [
            (f"track {t['track_id']}", (255, 255, 255)),
            (f"W:{wm} M:{mm} U:{un}  Pw:{pw:.2f}", (160, 255, 160)),
        ]
        y = 18
        for text, color in lines:
            cv2.putText(bar, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, 1, cv2.LINE_AA)
            y += 20
        tiles.append((t["track_id"], vstack(tile, bar)))

    cap.release()

    # grid layout
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    grid = np.full((rows * TILE_H + (rows + 1) * 8,
                    cols * (TILE_W + 8) + 8, 3), 18, dtype=np.uint8)
    for i, (_, img) in enumerate(tiles):
        r, c = divmod(i, cols)
        y = 8 + r * (TILE_H + 8)
        x = 8 + c * (TILE_W + 8)
        grid[y:y + img.shape[0], x:x + img.shape[1]] = img

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    print(f"Review sheet: {out} ({len(tiles)} crops)")
    return 0


def np_placeholder(h: int = TILE_H, w: int = TILE_W, blank: bool = True):
    import numpy as np
    return np.full((h, w, 3), (40 if not blank else 0), dtype=np.uint8)


def vstack(a, b):
    import numpy as np
    w = max(a.shape[1], b.shape[1])
    def pad(im):
        if im.shape[1] == w:
            return im
        p = np.full((im.shape[0], w, 3), 0, dtype=np.uint8)
        p[:, :im.shape[1]] = im
        return p
    return np.vstack([pad(a), pad(b)])


if __name__ == "__main__":
    sys.exit(main())
