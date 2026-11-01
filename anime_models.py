"""Anime models: anime face detection + anime gender classification (ONNX).

Detector: deepghs/anime_face_detection (face_detect_v1.4_s) - YOLOv8-style
single-class face detector for anime/Manga images, ONNX, CPU-friendly.
Gender:   DOFOFFICIAL/animeGender-dvgg-0.8 (alpha resnet_tiny_418) - binary
female/male classifier designed for 224x224 anime HEAD crops.

Both run via onnxruntime on CPU. Preprocessing replicates the official
use.py of the gender model exactly: aspect-preserving resize to 224 and
top-left crop, BGR channel order, scaled to [0,1], no mean/std norm.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from common import MODELS_DIR

ANIME_DIR = MODELS_DIR / "anime"
FACE_MODEL = ANIME_DIR / "anime_face_v1.4_s.onnx"
FACE_THRESHOLD_JSON = ANIME_DIR / "face_threshold.json"
GENDER_MODEL = ANIME_DIR / "anime_gender_dvgg08_alpha.onnx"

HF_FACE = "https://huggingface.co/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_s/{name}"
HF_GENDER = "https://huggingface.co/DOFOFFICIAL/animeGender-dvgg-0.8/resolve/main/dvgg_0.8_alpha_418/resnet_tiny_418.onnx"


def ensure_models() -> None:
    """Download weights on first use (no auth needed)."""
    import json
    import subprocess
    import sys

    ANIME_DIR.mkdir(parents=True, exist_ok=True)
    if not FACE_MODEL.is_file():
        print("Downloading anime face detector (deepghs v1.4_s, ~45 MB)...")
        subprocess.run([sys.executable, "-c", (
            "import urllib.request;"
            f"urllib.request.urlretrieve({HF_FACE.format(name='model.onnx')!r},"
            f"{str(FACE_MODEL)!r})")], check=True)
    if not GENDER_MODEL.is_file():
        print("Downloading anime gender model (dvgg-0.8 alpha, ~45 MB)...")
        subprocess.run([sys.executable, "-c", (
            "import urllib.request;"
            f"urllib.request.urlretrieve({HF_GENDER!r},"
            f"{str(GENDER_MODEL)!r})")], check=True)
    if not FACE_THRESHOLD_JSON.is_file():
        try:
            subprocess.run([sys.executable, "-c", (
                "import urllib.request;"
                f"urllib.request.urlretrieve({HF_FACE.format(name='threshold.json')!r},"
                f"{str(FACE_THRESHOLD_JSON)!r})")], check=True)
        except Exception:
            pass


class AnimeFaceDetector:
    """YOLOv8-style anime face detector (deepghs v1.4_s), ONNX on CPU."""

    def __init__(self, conf: float = 0.30, imgsz: int = 640):
        import json
        import onnxruntime as ort

        ensure_models()
        self.conf = conf
        self.imgsz = imgsz
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (__import__("os").cpu_count() or 4))
        self.sess = ort.InferenceSession(str(FACE_MODEL), so,
                                         providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape  # e.g. [1,3,640,640] or dynamic
        if isinstance(shape[2], int) and shape[2] > 0:
            self.imgsz = shape[2]
        if isinstance(shape[3], int) and shape[3] > 0:
            self.imgsz = shape[3]
        # default threshold from the repo if available
        self.default_thr = 0.35
        try:
            with open(FACE_THRESHOLD_JSON, encoding="utf-8") as f:
                t = json.load(f)
            if isinstance(t, dict):
                v = t.get("face", t.get("threshold", 0.35))
                self.default_thr = float(v) if v else 0.35
        except Exception:
            pass

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        top = (self.imgsz - nh) // 2
        left = (self.imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[tuple[float, float, float, float], float]]:
        """Returns [((x, y, w, h), conf)] in original frame coordinates."""
        H, W = frame_bgr.shape[:2]
        canvas, r, left, top = self._letterbox(frame_bgr)
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0  # RGB, 0..1
        blob = blob.transpose(2, 0, 1)[None]
        out = self.sess.run(None, {self.input_name: blob})[0]
        arr = np.asarray(out)
        # normalize to (5, N): [cx, cy, w, h, score]
        if arr.ndim == 3:
            arr = arr[0]
        if arr.shape[0] > arr.shape[1]:      # (N, 5) -> (5, N)
            arr = arr.T
        if arr.shape[0] == 5:
            boxes = arr[:4]
            scores = arr[4]
        elif arr.shape[0] == 6:              # some exports add class id row
            boxes = arr[:4]
            scores = arr[4]
        else:                                 # (4+nc, N) head: apply sigmoid
            boxes = arr[:4]
            scores = 1.0 / (1.0 + np.exp(-arr[4]))
        keep = scores >= max(self.conf, 0.05)
        boxes, scores = boxes[:, keep], scores[keep]
        if boxes.size == 0:
            return []
        # cxcywh -> xywh in network scale
        cx, cy, bw, bh = boxes
        x0 = cx - bw / 2.0
        y0 = cy - bh / 2.0
        rects = np.stack([x0, y0, bw, bh], axis=1)
        # NMS
        idxs = cv2.dnn.NMSBoxes(
            rects.tolist(), scores.tolist(),
            score_threshold=max(self.conf, 0.05), nms_threshold=0.45,
        )
        out: list[tuple[tuple[float, float, float, float], float]] = []
        if idxs is not None:
            for i in np.array(idxs).reshape(-1):
                X, Y, BW, BH = rects[i] / r
                X -= left / r
                Y -= top / r
                out.append(((max(0.0, X), max(0.0, Y), BW, BH), float(scores[i])))
        return out


class AnimeGenderClassifier:
    """dvgg-0.8 alpha gender classifier on head crops (fail-open: -> None)."""

    CLASSES = ["female", "male"]

    def __init__(self, threshold: float = 0.80):
        import onnxruntime as ort

        ensure_models()
        self.threshold = threshold
        self.count = 0
        self.errors = 0
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (__import__("os").cpu_count() or 4) // 2)
        self.sess = ort.InferenceSession(str(GENDER_MODEL), so,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    @staticmethod
    def _prep(crop_bgr: np.ndarray) -> np.ndarray:
        """Official cmpgraph_224x224_dret preprocessing (BGR kept, /255)."""
        h, w = crop_bgr.shape[:2]
        if h > w:
            wnew = 224
            hnew = int(np.round(224 / w * h))
            img2 = cv2.resize(crop_bgr, (wnew, hnew), interpolation=cv2.INTER_LANCZOS4)
            img2 = img2[0:224, 0:224]
        elif w > h:
            hnew = 224
            wnew = int(np.round(224 / h * w))
            img2 = cv2.resize(crop_bgr, (wnew, hnew), interpolation=cv2.INTER_LANCZOS4)
            img2 = img2[0:224, 0:224]
        else:
            img2 = cv2.resize(crop_bgr, (224, 224), interpolation=cv2.INTER_LANCZOS4)
        x = img2.astype(np.float32) / 255.0
        return x.transpose(2, 0, 1)[None]   # CHW

    def classify(self, crop_bgr: np.ndarray) -> tuple[str | None, float]:
        """Returns ("Woman"|"Man"|None, confidence 0..1). None = uncertain."""
        self.count += 1
        try:
            if crop_bgr.size == 0 or crop_bgr.shape[0] < 24 or crop_bgr.shape[1] < 24:
                self.errors += 1
                return None, 0.0
            x = self._prep(crop_bgr)
            out = self.sess.run(None, {self.input_name: x})[0]
            logits = np.asarray(out).reshape(-1)[:2]
            e = np.exp(logits - logits.max())
            probs = e / e.sum()
            p_female, p_male = float(probs[0]), float(probs[1])
            if p_female >= self.threshold:
                return "Woman", p_female
            if p_male >= self.threshold:
                return "Man", p_male
            return None, max(p_female, p_male)
        except Exception:
            self.errors += 1
            return None, 0.0

    @staticmethod
    def head_crop(frame_bgr: np.ndarray, face_box) -> np.ndarray:
        """Expand a face box slightly to a head crop (hair context helps)."""
        H, W = frame_bgr.shape[:2]
        x, y, w, h = face_box
        px, py = 0.25 * w, 0.35 * h       # generous hair/forehead margin
        x0 = max(0, int(x - px))
        y0 = max(0, int(y - py))
        x1 = min(W, int(x + w + px))
        y1 = min(H, int(y + h + py))
        return frame_bgr[y0:y1, x0:x1]

    @staticmethod
    def face_to_character_box(face_box, W: int, H: int,
                              width_scale: float = 1.9, height_scale: float = 3.4):
        """Anime characters have large heads: expand the face box downward to
        cover roughly head+torso (configurable via CLI --anime-body-scale)."""
        x, y, w, h = face_box
        nw = w * width_scale
        nh = h * height_scale
        nx = x + w / 2.0 - nw / 2.0
        ny = y                                  # keep the top of the head
        nx = max(0.0, min(float(W) - nw * 0.4, nx))
        ny = max(0.0, ny - 0.1 * h)
        return (nx, ny, min(nw, W - nx), min(nh, H - ny))
