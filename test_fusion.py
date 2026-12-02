"""Smoke test: AnimeFusedGenderClassifier vs the head-only base classifier.

Samples frames from an anime video, detects faces, classifies each face with
BOTH classifiers, and prints disagreements (the fusion's recovered women /
extra vetoes). Read-only: no video is modified.
"""
from __future__ import annotations

import argparse
import faulthandler
import sys
from collections import Counter
from pathlib import Path

import cv2

from anime_models import (AnimeFaceDetector, AnimeFusedGenderClassifier,
                          AnimeGenderClassifier)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--watchdog", type=int, default=240,
                    help="dump all thread stacks if one sample takes > Ns")
    args = ap.parse_args()

    src = Path(args.input)
    cap = cv2.VideoCapture(str(src))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    det = AnimeFaceDetector(conf=args.conf, imgsz=640)
    base = AnimeGenderClassifier(threshold=0.80)
    fused = AnimeFusedGenderClassifier(threshold=0.80, use_tagger=False)

    stats = {"base": Counter(), "fused": Counter()}
    shown = 0
    for k in range(args.samples):
        idx = int(n * (k + 0.5) / args.samples)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            print(f"[{k + 1}/{args.samples}] frame {idx}: read failed",
                  flush=True)
            continue
        faulthandler.dump_traceback_later(args.watchdog, exit=True)
        t0 = __import__("time").perf_counter()
        dets = det.detect(frame)
        t1 = __import__("time").perf_counter()
        for box, dconf in dets:
            crop = AnimeGenderClassifier.head_crop(frame, box)
            lb, cb = base.classify(crop)
            lf, cf = fused.classify(crop)
            stats["base"][lb or "uncertain"] += 1
            stats["fused"][lf or "uncertain"] += 1
            if lb != lf:
                shown += 1
                if shown <= 12:
                    print(f"frame {idx}: base={lb}/{cb:.2f} -> "
                          f"fused={lf}/{cf:.2f} (face det {dconf:.2f}, "
                          f"crop {crop.shape[1]}x{crop.shape[0]})", flush=True)
        faulthandler.cancel_dump_traceback_later()
        print(f"[{k + 1}/{args.samples}] frame {idx}: {len(dets)} faces, "
              f"detect {t1 - t0:.1f}s, total "
              f"{__import__('time').perf_counter() - t0:.1f}s", flush=True)
    cap.release()
    print(f"\nbase : {dict(stats['base'])}", flush=True)
    print(f"fused: {dict(stats['fused'])}  (fusion stats: {fused.fusion_stats})",
          flush=True)
    diff = sum(1 for k2 in stats["base"]
               if stats["base"][k2] != stats["fused"].get(k2, 0))
    print(f"label categories changed: {diff}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
