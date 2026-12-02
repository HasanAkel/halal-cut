"""Verify the AnimeTagger runs through fast_ort (cv2.dnn) at useful speed."""
import time

import cv2

from anime_models import AnimeFaceDetector, AnimeGenderClassifier
from anime_tagger import AnimeTagger

cap = cv2.VideoCapture("HAIKUWI.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 1076)
ok, frame = cap.read()
det = AnimeFaceDetector(conf=0.30, imgsz=640)
dets = det.detect(frame)
print(f"faces: {len(dets)}", flush=True)

tagger = AnimeTagger()
print(f"tagger input size: {tagger.size}", flush=True)

for i, (box, dconf) in enumerate(dets):
    head = AnimeGenderClassifier.head_crop(frame, box)
    # body crop: from face bottom down, same width logic as the blur box
    H, W = frame.shape[:2]
    x, y, w, h = box
    bx0, by0 = max(0, int(x - 0.45 * w)), min(H - 1, int(y + 0.8 * h))
    bx1, by1 = min(W, int(x + w + 0.45 * w)), min(H, int(y + 3.0 * h))
    body = frame[by0:by1, bx0:bx1]
    t0 = time.perf_counter()
    tags = tagger.predict(body)
    dt = time.perf_counter() - t0
    top = sorted(tags.items(), key=lambda kv: -kv[1])[:6]
    print(f"face {i}: {dt:.2f}s  head={head.shape[1]}x{head.shape[0]} "
          f"body={body.shape[1]}x{body.shape[0]}\n    top: "
          + ", ".join(f"{t}={p:.2f}" for t, p in top), flush=True)
print("TAGGER_DONE", flush=True)
