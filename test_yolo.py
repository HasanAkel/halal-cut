"""Quick YOLO validation: extract frames from several ToS timestamps,
run person detection, save annotated previews."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2

from common import OUTPUT_DIR, WORKSPACE, ffmpeg
from video_blur import PersonDetector

SAMPLE = WORKSPACE / "sample" / "tos_test120.mov"
OUT = OUTPUT_DIR / "work" / "yolo_check"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    det = PersonDetector("yolo11n.pt", conf=0.25, imgsz=640)
    for t in (15, 30, 45, 60, 75, 90, 105):
        jpg = OUT / f"f{t}.jpg"
        subprocess.run([
            str(ffmpeg()), "-y", "-v", "error", "-ss", str(t),
            "-i", str(SAMPLE), "-frames:v", "1", str(jpg),
        ], check=True)
        img = cv2.imread(str(jpg))
        dets = det.detect(img)
        print(f"t={t:3d}s: {len(dets)} person(s)", end=" ")
        for box, conf in dets:
            print(f"[{box[0]:.0f},{box[1]:.0f} {box[2]:.0f}x{box[3]:.0f} c={conf:.2f}]", end=" ")
        print()
        for box, conf in dets:
            x, y, w, h = (int(v) for v in box)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.imwrite(str(OUT / f"f{t}_det.jpg"), img)
    print(f"annotated previews in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
