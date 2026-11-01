"""Measure a detector-based anime/live discriminator: run the anime face
detector and deepface's live-action face detector on sample frames of each
video; compare hit rates."""
from __future__ import annotations

import sys

import cv2

from anime_models import AnimeFaceDetector
from common import WORKSPACE

TESTS = [
    ("HAIKUWI(anime)", WORKSPACE / "HAIKUWI.mp4", (0.2, 0.4, 0.6, 0.8)),
    ("ToS(live)", WORKSPACE / "sample" / "tos_test120.mov", (0.2, 0.4, 0.6, 0.8)),
    ("Peach(3D)", WORKSPACE / "sample" / "peach_trailer_480p.mov", (0.3, 0.6)),
]


def main() -> int:
    from deepface import DeepFace

    adet = AnimeFaceDetector(conf=0.30)
    for name, path, qs in TESTS:
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        a_tot = l_tot = frames = 0
        for q in qs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * q))
            ok, frame = cap.read()
            if not ok:
                continue
            frames += 1
            small = cv2.resize(frame, (640, 640))
            a_tot += len(adet.detect(small))
            try:
                r = DeepFace.analyze(img_path=small[:, :, ::-1], actions=["gender"],
                                     detector_backend="opencv",
                                     enforce_detection=True, silent=True)
                l_tot += len(r) if isinstance(r, list) else 1
            except Exception:
                pass
        cap.release()
        print(f"{name:16s}: frames={frames} anime_faces={a_tot} "
              f"live_faces={l_tot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
