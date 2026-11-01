"""Experiment: how to classify the two hard women (img7 headscarf, img49)
reliably from person crops? Test: temp-file vs numpy, opencv vs retinaface."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

from common import OUTPUT_DIR, WORKSPACE
from video_blur import GenderClassifier, PersonDetector

CLIP = WORKSPACE / "output" / "proof" / "proof_clip.mp4"


def main() -> int:
    from deepface import DeepFace

    det = PersonDetector("yolo11n.pt", conf=0.35, imgsz=480)
    clf = GenderClassifier(0.80)
    cap = cv2.VideoCapture(str(CLIP))
    tmpdir = Path(tempfile.mkdtemp(prefix="dfprobe_"))
    for t in (1.0, 4.0, 7.0, 10.0):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        dets = det.detect(frame)
        main = max(dets, key=lambda d: d[0][2] * d[0][3])[0] if dets else None
        if main is None:
            continue
        crop = clf.person_crop(frame, main)
        p = tmpdir / f"t{int(t)}.png"
        cv2.imwrite(str(p), crop)
        print(f"--- t={t} crop={crop.shape}")
        for backend in ("opencv", "retinaface"):
            for mode in ("path", "array"):
                try:
                    r = DeepFace.analyze(
                        img_path=str(p) if mode == "path" else crop,
                        actions=["gender"], detector_backend=backend,
                        enforce_detection=True, silent=True)
                    if isinstance(r, dict):
                        r = [r]
                    out = [(x.get("dominant_gender"),
                            round(x.get("gender", {}).get(x.get("dominant_gender"), 0), 3))
                           for x in r]
                    print(f"  {backend:10s} {mode:5s}: {out}")
                except Exception as e:
                    print(f"  {backend:10s} {mode:5s}: EXC {type(e).__name__}")
    cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
