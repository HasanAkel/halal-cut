"""Probe: what does DeepFace.represent(model_name='Gender') actually return?
Uses the two actor crops from t=30s (person0=bearded man, person1=woman)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2

from common import OUTPUT_DIR, WORKSPACE, ffmpeg
from video_blur import PersonDetector

SAMPLE = WORKSPACE / "sample" / "tos_test120.mov"
OUT = OUTPUT_DIR / "work" / "gender_probe"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    from deepface import DeepFace

    det = PersonDetector("yolo11n.pt", conf=0.30, imgsz=640)
    jpg = OUT / "f30.jpg"
    subprocess.run([
        str(ffmpeg()), "-y", "-v", "error", "-ss", "30",
        "-i", str(SAMPLE), "-frames:v", "1", str(jpg),
    ], check=True)
    img = cv2.imread(str(jpg))
    dets = det.detect(img)
    crops = []
    for i, (box, conf) in enumerate(dets[:2]):
        x, y, w, h = box
        H, W = img.shape[:2]
        fh = max(32, int(0.45 * h))
        fw = max(32, int(0.60 * w))
        cx = int(x + w / 2)
        x0 = max(0, min(W - fw, cx - fw // 2))
        y0 = max(0, min(H - 32, int(y)))
        crop = img[y0:min(H, y0 + fh), x0:min(W, x0 + fw)]
        p = OUT / f"crop{i}.jpg"
        cv2.imwrite(str(p), crop)
        crops.append(p)

    for backend in ("skip", "opencv"):
        for p in crops:
            print(f"=== backend={backend} img={p.name}")
            try:
                res = DeepFace.represent(
                    img_path=str(p),
                    model_name="Gender",
                    detector_backend=backend,
                    enforce_detection=False,
                )
                s = json.dumps(res, default=str)
                print(s[:1200])
            except Exception as e:
                print(f"  EXCEPTION: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
