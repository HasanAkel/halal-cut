"""Parity + speed check: accelerated (OpenVINO / Iris Xe) vs reference CPU.

Run after changing models, OpenVINO versions or drivers:

    C:\\pm\\vc\\Scripts\\python validate_accel.py --input clip.mp4 --frames 24

Checks
  1. YOLO person boxes: GPU IR vs PyTorch CPU (match rate at IoU 0.7)
  2. Gender: the batched pipeline vs the ORIGINAL per-crop
     DeepFace.analyze(yunet) path. Reports label agreement and the largest
     P difference. Any reference-Woman/accelerated-Man (or reverse) flip is
     printed as a FAIL line.
  3. OpenCLIP embeddings: cosine similarity GPU vs torch
Exit code 1 when gender labels disagree or a man/woman flip appears.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np


def _frames(path: str, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1000
    out = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / n))
        ok, f = cap.read()
        if ok:
            out.append(f)
    cap.release()
    return out


def _iou(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def reference_classify(crop: np.ndarray, threshold: float):
    """The pre-acceleration GenderClassifier logic, verbatim semantics:
    DeepFace.analyze(yunet) per view, owned face, same vote rules."""
    from deepface import DeepFace

    from video_blur import GenderClassifier
    H = crop.shape[0]
    views = [crop[: max(32, int(H * f)), :] for f in (0.55, 0.70)]
    views = [v for v in views if v.shape[0] >= 32 and v.shape[1] >= 32] or [crop]
    best_w = best_m = None
    for v in views:
        img = GenderClassifier._shrink_for_gender(v)
        try:
            res = DeepFace.analyze(img_path=img, actions=["gender"],
                                   detector_backend="yunet",
                                   enforce_detection=True, silent=True)
        except Exception:
            continue
        res = res if isinstance(res, list) else [res]
        r0 = GenderClassifier._owned_face(res, img)
        if r0 is None:
            continue
        dom = r0["dominant_gender"]
        conf = float(r0["gender"][dom]) / 100.0
        if dom == "Woman":
            if conf >= threshold:
                return "Woman", conf
            best_w = conf if best_w is None else max(best_w, conf)
        elif conf >= 0.85:
            best_m = conf if best_m is None else max(best_m, conf)
        if best_m is not None and best_m >= 0.95:
            break
    if best_w is not None:
        return None, best_w
    if best_m is not None:
        return "Man", best_m
    return None, 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--yolo", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--threshold", type=float, default=0.80)
    args = ap.parse_args()

    frames = _frames(args.input, args.frames)
    print(f"{len(frames)} frames sampled from {args.input}")
    import ov_accel
    print("accelerator:", ov_accel.describe())

    # ---- 1. YOLO
    import video_blur
    os.environ["HALAL_ACCEL"] = "off"
    ref_det = video_blur.PersonDetector(args.yolo, 0.35, args.imgsz)
    os.environ["HALAL_ACCEL"] = "auto"
    acc_det = video_blur.PersonDetector(args.yolo, 0.35, args.imgsz)
    for d in (ref_det, acc_det):
        d.detect(frames[0])
    t0 = time.time(); R = [ref_det.detect(f) for f in frames]; tr = time.time() - t0
    t0 = time.time(); A = [acc_det.detect(f) for f in frames]; ta = time.time() - t0
    tot = sum(len(r) for r in R)
    hit = sum(1 for r, a in zip(R, A) for b, _ in r
              if max([_iou(b, x) for x, _ in a] or [0]) >= 0.7)
    print(f"[yolo] ref {tr / len(frames) * 1000:.0f} ms/f, accel "
          f"{ta / len(frames) * 1000:.0f} ms/f | ref boxes {tot}, accel "
          f"{sum(len(a) for a in A)}, matched@0.7 {hit}/{tot}")

    # ---- 2. gender on reference boxes (largest 8 per frame). Accelerator
    # parity is checked on the deepface rules alone (the reference path has
    # no CLIP fusion); fusion is a separate, deliberate decision change.
    os.environ["HALAL_GENDER_FUSION"] = "0"
    clf = video_blur.GenderClassifier(args.threshold)
    crops = []
    for f, r in zip(frames, R):
        for b, _ in sorted(r, key=lambda d: -d[0][2] * d[0][3])[:8]:
            crops.append(clf.person_crop(f, b))
    reference_classify(crops[0], args.threshold)   # warm
    clf.classify_many(crops[:2])                    # warm
    t0 = time.time(); ref = [reference_classify(c, args.threshold) for c in crops]
    tr = time.time() - t0
    t0 = time.time(); acc = clf.classify_many(crops); ta = time.time() - t0
    agree = sum(1 for a, b in zip(ref, acc) if a[0] == b[0])
    flips = [(i, a, b) for i, (a, b) in enumerate(zip(ref, acc))
             if {a[0], b[0]} == {"Woman", "Man"}]
    dmax = max((abs(a[1] - b[1]) for a, b in zip(ref, acc)
                if a[1] and b[1]), default=0.0)
    print(f"[gender] {len(crops)} crops | ref {tr:.1f}s "
          f"({tr / len(crops) * 1000:.0f} ms/crop), batched accel {ta:.1f}s "
          f"({ta / len(crops) * 1000:.0f} ms/crop) | label agreement "
          f"{agree}/{len(crops)} | max |dP| {dmax:.4f}")
    print(f"[gender] labels ref: Woman {sum(r[0] == 'Woman' for r in ref)}, "
          f"Man {sum(r[0] == 'Man' for r in ref)}, uncertain "
          f"{sum(r[0] is None for r in ref)}")
    for i, a, b in flips:
        print(f"[gender] FAIL man/woman flip crop {i}: ref {a} accel {b}")
    for i, (a, b) in enumerate(zip(ref, acc)):
        if a[0] != b[0] and (i, a, b) not in flips:
            print(f"[gender] differs crop {i}: ref {a} accel {b}")

    # ---- 3. CLIP
    try:
        import torch
        import appearance_gender as ag
        sub = crops[:32]
        model, _pp, _t = ag._lazy_clip()
        acc_e = ag.encode_crops(sub)
        os.environ["HALAL_ACCEL"] = "off"
        import ov_accel as oa
        saved = oa._CLIP["runner"]
        oa._CLIP["runner"] = False
        ref_e = ag.encode_crops(sub)
        oa._CLIP["runner"] = saved
        os.environ["HALAL_ACCEL"] = "auto"
        cos = (acc_e * ref_e).sum(-1)
        v_ref = [ag.verdict_from_emb(e, {})[0] for e in ref_e]
        v_acc = [ag.verdict_from_emb(e, {})[0] for e in acc_e]
        print(f"[clip] cosine min {float(cos.min()):.4f} mean "
              f"{float(cos.mean()):.4f} | verdict agreement "
              f"{sum(a == b for a, b in zip(v_ref, v_acc))}/{len(sub)}")
    except Exception as e:
        print(f"[clip] skipped: {type(e).__name__}: {e}")

    bad = bool(flips) or agree < len(crops)
    print("RESULT:", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.exit(main())
