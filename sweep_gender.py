"""Classify all deepface dataset images -> pick clear male/female faces for
the controlled discrimination-proof clip. Ground truth is then confirmed
visually before composing the clip."""
from __future__ import annotations

import sys
from pathlib import Path

DS = Path(__file__).resolve().parent / "models" / "deepface-master" / "tests" / "unit" / "dataset"


def main() -> int:
    from deepface import DeepFace
    rows = []
    imgs = sorted(DS.glob("img*.jpg"))
    print(f"classifying {len(imgs)} images (opencv detector)...")
    for p in imgs:
        try:
            res = DeepFace.analyze(
                img_path=str(p), actions=["gender"],
                detector_backend="opencv", enforce_detection=True, silent=True,
            )
            if isinstance(res, dict):
                res = [res]
            for r in res:
                dom = r.get("dominant_gender")
                sc = r.get("gender", {})
                region = r.get("region", {})
                rows.append((p.name, dom, sc.get("Woman", 0), sc.get("Man", 0),
                             region.get("w", 0)))
        except Exception as e:
            rows.append((p.name, f"ERR:{type(e).__name__}", 0, 0, 0))
    print("\nimage   dominant  P(W)   P(M)  face_w")
    for name, dom, pw, pm, fw in rows:
        print(f"{name:10s} {str(dom):8s} {pw:6.2f} {pm:6.2f} {fw:6d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
