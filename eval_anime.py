"""Evaluate anime face detector + gender classifier on HAIKUWI sample frames.
Prints per-frame results and saves crops for visual ground-truthing."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

from anime_models import AnimeFaceDetector, AnimeGenderClassifier
from common import WORKSPACE

EVAL = WORKSPACE / "output" / "anime_eval"


def main() -> int:
    det = AnimeFaceDetector(conf=0.30)
    clf = AnimeGenderClassifier(threshold=0.80)
    crops_dir = EVAL / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    totals = {"Woman": 0, "Man": 0, None: 0}
    for jpg in sorted(EVAL.glob("f_*s.jpg")):
        img = cv2.imread(str(jpg))
        if img is None:
            continue
        dets = det.detect(img)
        line = []
        for i, (box, conf) in enumerate(dets):
            head = clf.head_crop(img, box)
            label, gconf = clf.classify_head(head)
            totals[label] = totals.get(label, 0) + 1
            line.append(f"[{box[0]:.0f},{box[1]:.0f} {box[2]:.0f}x{box[3]:.0f} "
                        f"d={conf:.2f} -> {label} {gconf:.2f}]")
            # save crop for visual check
            x, y, w, h = (int(v) for v in box)
            pad = int(0.3 * w)
            c = img[max(0, y - pad):min(img.shape[0], y + h + pad),
                    max(0, x - pad):min(img.shape[1], x + w + pad)]
            if c.size:
                cv2.imwrite(str(crops_dir / f"{jpg.stem}_p{i}_{label or 'unc'}_{gconf:.2f}.jpg"), c)
        print(f"{jpg.name}: {len(dets)} face(s) " + " ".join(line))
    print(f"\ntotals: Woman={totals.get('Woman', 0)} Man={totals.get('Man', 0)} "
          f"uncertain={totals.get(None, 0)}")
    print(f"crops saved to {crops_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
