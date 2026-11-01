"""Option B eval: deepghs ml-danbooru-onnx (ml_caformer_m36_dec-5-97527)
tagger on the same 17 eval crops. Gender-ish tags: 1girl/1boy/2girls...
Also serves as head-shot detector sanity: tags like 'hair', 'face'."""
from __future__ import annotations

import csv
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from common import WORKSPACE

MODELS = WORKSPACE / "models" / "anime"
MODEL_PATH = MODELS / "ml_caformer_m36_dec-5-97527.onnx"
TAGS_PATH = MODELS / "ml_danbooru_tags.csv"
URL = "https://huggingface.co/deepghs/ml-danbooru-onnx/resolve/main/"
CROPS = WORKSPACE / "output" / "anime_eval" / "crops"


def ensure() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.is_file():
        print("downloading ml_caformer (~130 MB)...")
        urllib.request.urlretrieve(URL + "ml_caformer_m36_dec-5-97527.onnx",
                                   str(MODEL_PATH))
    if not TAGS_PATH.is_file():
        print("downloading tags.csv...")
        urllib.request.urlretrieve(
            URL + "tags.csv", str(TAGS_PATH))


def main() -> int:
    import onnxruntime as ort

    ensure()
    with open(TAGS_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    names = [r[0] for r in rows[1:]]   # tags.csv: tag,root,pos,count
    gender_idx = {n: i for i, n in enumerate(names)
                  if n in {"1girl", "2girls", "3girls", "1boy", "2boys",
                           "1other", "multiple_girls", "multiple_boys"}}
    print(f"tags: {len(names)}, gender-tag idx: {gender_idx}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(MODEL_PATH), so,
                                providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    size = (inp.shape[2], inp.shape[3]) if isinstance(inp.shape[2], int) else (448, 448)

    def prep(crop):
        # danbooru taggers: resize (not keep-ratio), RGB, float 0..1
        img = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        x = img[:, :, ::-1].astype(np.float32) / 255.0
        return x.transpose(2, 0, 1)[None]

    for jpg in sorted(CROPS.glob("*.jpg")):
        img = cv2.imread(str(jpg))
        if img is None:
            continue
        out = sess.run(None, {inp.name: prep(img)})[0].reshape(-1)
        probs = 1 / (1 + np.exp(-out)) if out.min() < 0 or out.max() > 1 else out
        hits = {}
        for n, i in gender_idx.items():
            if probs[i] >= 0.30:
                hits[n] = round(float(probs[i]), 3)
        top = sorted(hits.items(), key=lambda kv: -kv[1])[:3]
        print(f"{jpg.name:38s} -> {top}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
