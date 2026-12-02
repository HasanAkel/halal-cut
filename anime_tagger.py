"""Optional danbooru body tagger for the anime fusion classifier.

Wraps deepghs/ml-danbooru-onnx (ml_caformer_m36_dec-5-97527, ~130 MB ONNX).
Unlike the earlier face-crop experiment (eval_danbooru.py, rejected because
face crops produced contradictory 1girl/1boy tags), this is meant for BODY
crops (torso/full-character, below the face) where clothing/silhouette tags
are reliable gender evidence.

Runs through fast_ort (cv2.dnn execution with real-ort fallback).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from common import WORKSPACE

MODELS = WORKSPACE / "models" / "anime"
MODEL_PATH = MODELS / "ml_caformer_m36_dec-5-97527.onnx"
TAGS_PATH = MODELS / "ml_danbooru_tags.csv"
URL = "https://huggingface.co/deepghs/ml-danbooru-onnx/resolve/main/"

# tags worth tracking for body-gender fusion + diagnostics
BODY_TAGS = [
    "1girl", "2girls", "1boy", "2boys", "multiple_girls", "multiple_boys",
    "school_uniform", "serafuku", "skirt", "dress", "ribbons", "bow",
    "long_hair", "very_long_hair", "twintails", "ponytail", "braids",
    "short_hair", "pants", "shorts", "collar", "cleavage", "large_breasts",
    "flat_chest", "wide_hips", "muscular", "bishounen",
]


def ensure() -> None:
    import subprocess
    import sys

    MODELS.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.is_file():
        print("Downloading ml_caformer tagger (~130 MB)...", flush=True)
        subprocess.run([sys.executable, "-c", (
            "import urllib.request;"
            f"urllib.request.urlretrieve({URL + MODEL_PATH.name!r},"
            f"{str(MODEL_PATH)!r})")], check=True)
    if not TAGS_PATH.is_file():
        print("Downloading tags.csv...", flush=True)
        subprocess.run([sys.executable, "-c", (
            "import urllib.request;"
            f"urllib.request.urlretrieve({URL + 'tags.csv'!r},"
            f"{str(TAGS_PATH)!r})")], check=True)


class AnimeTagger:
    """Tag a crop with danbooru tags; predict() returns {tag: prob}."""

    def __init__(self):
        import csv

        import fast_ort

        ensure()
        with open(TAGS_PATH, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.names = [r[0] for r in rows[1:]]     # tags.csv: tag,root,pos,count
        self.idx = {n: i for i, n in enumerate(self.names)}
        so = fast_ort.SessionOptions()
        so.intra_op_num_threads = max(1, (__import__("os").cpu_count() or 4) // 2)
        self.sess = fast_ort.Session(str(MODEL_PATH), so,
                                     providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        shp = inp.shape
        self.size = ((shp[2], shp[3])
                     if isinstance(shp[2], int) and isinstance(shp[3], int)
                     else (448, 448))
        self.count = 0
        self.errors = 0

    def prep(self, crop_bgr: np.ndarray) -> np.ndarray:
        # danbooru taggers are trained on illustrations >= 448 px: upscale
        # small video crops with LANCZOS (INTER_AREA is only for downscaling)
        h, w = crop_bgr.shape[:2]
        interp = cv2.INTER_AREA if max(h, w) > max(self.size) else cv2.INTER_LANCZOS4
        img = cv2.resize(crop_bgr, self.size, interpolation=interp)
        x = img[:, :, ::-1].astype(np.float32) / 255.0
        return x.transpose(2, 0, 1)[None]

    def predict(self, crop_bgr: np.ndarray,
                only: list[str] | None = None) -> dict[str, float]:
        """{tag: probability} for `only` (default: BODY_TAGS present in model)."""
        self.count += 1
        try:
            if crop_bgr is None or crop_bgr.size == 0:
                self.errors += 1
                return {}
            want = only or [t for t in BODY_TAGS if t in self.idx]
            x = self.prep(crop_bgr)
            out = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0]
            out = np.asarray(out).reshape(-1)
            probs = 1 / (1 + np.exp(-out)) if (out.min() < 0 or out.max() > 1) \
                else out
            return {t: float(probs[self.idx[t]]) for t in want
                    if t in self.idx and self.idx[t] < len(probs)}
        except Exception:
            self.errors += 1
            return {}
