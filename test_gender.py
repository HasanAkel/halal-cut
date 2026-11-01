"""Verify: gender predictions on ToS t=30s (p0 = bearded man, p1 = woman)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2

from common import OUTPUT_DIR, WORKSPACE, ffmpeg
from video_blur import GenderClassifier, PersonDetector

SAMPLE = WORKSPACE / "sample" / "tos_test120.mov"
OUT = OUTPUT_DIR / "work" / "gender_verify"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    det = PersonDetector("yolo11n.pt", conf=0.30, imgsz=640)
    clf = GenderClassifier(0.60)

    for t in (30, 100):
        jpg = OUT / f"f{t}.jpg"
        subprocess.run([
            str(ffmpeg()), "-y", "-v", "error", "-ss", str(t),
            "-i", str(SAMPLE), "-frames:v", "1", str(jpg),
        ], check=True)
        img = cv2.imread(str(jpg))
        dets = det.detect(img)
        print(f"--- t={t}s")
        for i, (box, conf) in enumerate(dets):
            woman, gconf = clf.is_woman(img, box)
            print(f"  person{i}: box={tuple(int(v) for v in box)} -> "
                  f"is_woman={woman} gconf={gconf:.2f}")
            # save exactly what the classifier sees
            H, W = img.shape[:2]
            x, y, w, h = box
            fh = max(32, int(0.45 * h))
            fw = max(32, int(0.60 * w))
            cx = int(x + w / 2)
            x0 = max(0, min(W - fw, cx - fw // 2))
            y0 = max(0, min(H - 32, int(y)))
            crop = img[y0:min(H, y0 + fh), x0:min(W, x0 + fw)]
            cv2.imwrite(str(OUT / f"f{t}_p{i}.jpg"), crop)
    print(f"crops in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
