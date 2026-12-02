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

        import fast_ort

        ensure_models()
        self.conf = conf
        self.imgsz = imgsz
        so = fast_ort.SessionOptions()
        so.intra_op_num_threads = max(1, (__import__("os").cpu_count() or 4))
        # fast_ort: cv2.dnn execution with automatic real-ort fallback
        # (onnxruntime's MLAS pathologically slow on this machine)
        self.sess = fast_ort.Session(str(FACE_MODEL), so,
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
        import fast_ort

        ensure_models()
        self.threshold = threshold
        self.count = 0
        self.errors = 0
        so = fast_ort.SessionOptions()
        so.intra_op_num_threads = max(1, (__import__("os").cpu_count() or 4) // 2)
        # fast_ort: cv2.dnn execution with automatic real-ort fallback
        self.sess = fast_ort.Session(str(GENDER_MODEL), so,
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


class AnimeBodyHeuristics:
    """Cheap CPU-only BODY signals for anime gender fusion.

    Anime faces are tiny and androgynous, but bodies/hair differ: long hair
    flows down beside the torso, skirts/dresses change the lower silhouette.
    This class extracts a *long-hair* score from a head+torso crop given the
    face box location inside it:

      1. sample the hair color: pixels in a ring around the face box that
         are NOT anime-skin tone and NOT near-white (highlights); keep the
         dominant color cluster;
      2. measure how much of the region beside/below the face (where long
         hair would hang) matches that hair color;
      3. return 0..1 (0 = no hair below the face, 1 = heavy hair flow).

    It is a heuristic, not a classifier: use it only as a supporting vote in
    the fusion classifier, never alone.
    """

    @staticmethod
    def _is_skin(bgr: np.ndarray) -> np.ndarray:
        """Anime skin mask: bright, slightly warm pixels (loose)."""
        b, g, r = cv2.split(bgr.astype(np.int16))
        return (r > 140) & (g > 90) & (b > 70) & (r > g) & (g >= b - 15) \
            & (r - b < 110) & (r < 255)

    @classmethod
    def long_hair_score(cls, crop_bgr: np.ndarray,
                        face_box: tuple[float, float, float, float]) -> float:
        """0..1 long-hair-likeness of the crop. face_box is in crop coords."""
        if crop_bgr.size == 0:
            return 0.0
        H, W = crop_bgr.shape[:2]
        scale = max(1.0, max(H, W) / 160.0)
        small = cv2.resize(crop_bgr, (max(8, int(W / scale)),
                                      max(8, int(H / scale))),
                           interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        fx, fy, fw, fh = (v / scale for v in face_box)

        # 1) hair color from the ring around the face (hair frames the face)
        rx0, ry0 = max(0, int(fx - 0.55 * fw)), max(0, int(fy - 0.55 * fh))
        rx1, ry1 = min(w, int(fx + 1.55 * fw)), min(h, int(fy + 1.75 * fh))
        ring = small[ry0:ry1, rx0:rx1].copy()
        if ring.size == 0:
            return 0.0
        skin = cls._is_skin(ring)
        bright = ring.mean(axis=2) > 225          # white highlights / bg
        cand = ~(skin | bright)
        px = ring[cand]
        if px.shape[0] < 20:
            return 0.0
        # dominant color = median of the darkest half (hair is usually the
        # darker non-skin cluster around the head)
        lum = px.mean(axis=1)
        dark = px[lum <= np.median(lum)]
        hair = np.median(dark, axis=0) if dark.shape[0] >= 8 else np.median(px, axis=0)

        # 2) how much of the beside/below region matches the hair color
        bx0 = max(0, int(fx - 0.9 * fw))
        bx1 = min(w, int(fx + 1.9 * fw))
        by0 = min(h - 1, int(fy + 0.85 * fh))     # from below the chin
        by1 = min(h, int(fy + 3.4 * fh))          # down over the torso
        if by1 <= by0 or bx1 <= bx0:
            return 0.0
        region = small[by0:by1, bx0:bx1].astype(np.int16)
        if region.size == 0:
            return 0.0
        dist = np.abs(region - hair.reshape(1, 1, 3)).sum(axis=2)
        match = (dist < 110.0) & ~cls._is_skin(region.astype(np.uint8))
        frac = float(match.mean())

        # vertical continuity: hair forms tall connected runs, noise does not
        col_runs = np.zeros((region.shape[0], region.shape[1]), dtype=bool)
        col_runs[match] = True
        runs = 0
        for col in range(col_runs.shape[1]):
            run = best = 0
            for v in col_runs[:, col]:
                run = run + 1 if v else 0
                best = max(best, run)
            if best >= region.shape[0] * 0.25:
                runs += 1
        continuity = min(1.0, runs / max(1, col_runs.shape[1] * 0.35))
        return float(min(1.0, (0.65 * min(1.0, frac / 0.30)) +
                         (0.35 * continuity)))


# --------------------------------------------------------------------------- WD14 confirm gate

_WD14_CACHE: dict = {"ready": False, "ok": False}


# Body/curve tags that mark a woman as "fitna" (sexualized silhouette).
# Ordinary clothed girls / sports-anime managers must NOT pass this bar.
FITNA_CURVE_TAGS = {
    "large_breasts": 1.0,
    "huge_breasts": 1.25,
    "enormous_breasts": 1.4,
    "cleavage": 1.0,
    "underboob": 1.1,
    "sideboob": 1.0,
    "wide_hips": 0.9,
    "thick_thighs": 0.9,
    "curvy": 1.0,
    "hourglass_figure": 1.1,
    "narrow_waist": 0.6,
    "navel": 0.7,
    "midriff": 0.7,
    "bare_shoulders": 0.45,
    "collarbone": 0.35,
    "skindentation": 0.8,
    "bikini": 1.2,
    "swimsuit": 1.0,
    "lingerie": 1.3,
    "nude": 1.5,
    "partially_nude": 1.2,
}


def _wd14_tags(crop_bgr: np.ndarray) -> dict[str, float]:
    from imgutils.tagging import get_wd14_tags
    from PIL import Image
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tags = get_wd14_tags(Image.fromarray(rgb), general_threshold=0.05,
                         fmt="general")
    return {k: float(v or 0.0) for k, v in tags.items()}


def fitna_curve_score(tags: dict[str, float]) -> tuple[float, list[str]]:
    """Weighted sum of curve/sexualization tags. Returns (score, hit list)."""
    hits = []
    score = 0.0
    for tag, weight in FITNA_CURVE_TAGS.items():
        p = float(tags.get(tag, 0.0) or 0.0)
        if p >= 0.35:
            score += weight * p
            hits.append(f"{tag}={p:.2f}")
    return score, hits


def confirm_woman_wd14(
    crop_bgr: np.ndarray,
    min_girl: float = 0.70,
    margin: float = 0.15,
    min_side: int = 72,
    require_fitna: bool = True,
    min_fitna: float = 1.15,
) -> tuple[bool, float, float, str]:
    """Final anime blur gate: confirmed woman AND (optional) fitna curves.

    Men-protection first (1boy / male_focus / tiny crop). Then 1girl bar.
    When require_fitna=True (anime default), also demand a strong WD14
    curve/sexualization score so ordinary girls and sports-anime cast are
    left alone — only clear "fitna" figures get blurred.

    Returns (ok_to_blur, p_1girl, p_1boy, reason). Fail-open on uncertainty.
    """
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
        return False, 0.0, 0.0, "no crop"
    h, w = crop_bgr.shape[:2]
    if min(h, w) < min_side:
        return False, 0.0, 0.0, f"crop too small {w}x{h} (min side {min_side})"
    try:
        tags = _wd14_tags(crop_bgr)
        p_g = float(tags.get("1girl", 0.0) or 0.0)
        p_b = float(tags.get("1boy", 0.0) or 0.0)
        p_mf = float(tags.get("male_focus", 0.0) or 0.0)
    except Exception as e:
        return False, 0.0, 0.0, f"wd14 error: {type(e).__name__}"
    if p_mf >= 0.25:
        return False, p_g, p_b, f"WD14 MAN VETO male_focus={p_mf:.2f}"
    if p_b >= 0.20:
        return False, p_g, p_b, f"WD14 MAN VETO 1boy={p_b:.2f} >= 0.20"
    if p_b >= p_g + 0.05:
        return False, p_g, p_b, f"WD14 MAN VETO 1boy={p_b:.2f} > 1girl={p_g:.2f}"
    if p_g < min_girl:
        return False, p_g, p_b, f"WD14 1girl={p_g:.2f} < {min_girl}"
    if p_g < p_b + margin:
        return False, p_g, p_b, (f"WD14 margin 1girl={p_g:.2f} - 1boy={p_b:.2f} "
                                 f"< {margin}")
    if require_fitna:
        fscore, hits = fitna_curve_score(tags)
        if fscore < min_fitna:
            return False, p_g, p_b, (
                f"not fitna score={fscore:.2f} < {min_fitna} "
                f"(hits={hits[:4] or 'none'})")
        return True, p_g, p_b, (
            f"fitna blur 1girl={p_g:.2f} score={fscore:.2f} "
            f"[{', '.join(hits[:4])}]")
    return True, p_g, p_b, f"WD14 confirm 1girl={p_g:.2f} 1boy={p_b:.2f}"


class AnimeFusedGenderClassifier:
    """Drop-in replacement for AnimeGenderClassifier that fuses the face
    gender model with body signals (hair heuristic now, danbooru body tagger
    when available). Same classify() interface, same audit semantics.

    Fusion (fail-open, man-veto preserved):
      Woman vote if the face model is confident, OR face model leans female
      AND body signals agree (long hair / tagger 1girl).
      Man vote (veto) if the face model says male with high confidence, or
      the tagger says 1boy strongly.
      Everything else -> uncertain (None).
    """

    def __init__(self, threshold: float = 0.80, use_tagger: bool = False):
        self.base = AnimeGenderClassifier(threshold=threshold)
        self.heur = AnimeBodyHeuristics()
        self.threshold = threshold
        self.count = 0          # mirror base counters for the audit JSON
        self.errors = 0
        self.tagger = None
        self.tagger_name = None
        if use_tagger:
            try:
                from anime_tagger import AnimeTagger
                self.tagger = AnimeTagger()
                self.tagger_name = "ml_caformer_m36 (danbooru body tags)"
                print("Fusion: body tagger enabled (~5s/crop on this machine)")
            except Exception as e:
                print(f"Fusion: tagger unavailable ({type(e).__name__}: {e}) "
                      "- face model + hair heuristic only")
        self.fusion_stats = {"woman_boost": 0, "veto_extra": 0}

    def classify(self, crop_bgr: np.ndarray) -> tuple[str | None, float]:
        """crop_bgr is the HEAD crop (same as base classifier)."""
        self.count += 1
        label, conf = self.base.classify(crop_bgr)
        if label == "Man" and conf >= 0.90:
            return label, conf                    # hard male: no body check
        p_fem = self._female_prob(crop_bgr)
        # locate the face inside the head crop: assume centered upper region
        h, w = crop_bgr.shape[:2]
        face_box = (0.20 * w, 0.18 * h, 0.60 * w, 0.55 * h)
        lh = self.heur.long_hair_score(crop_bgr, face_box)
        tag_f = None
        if self.tagger is not None:
            try:
                tags = self.tagger.predict(crop_bgr)
                tag_f = float(tags.get("1girl", 0.0))
                tag_m = float(tags.get("1boy", 0.0))
                if tag_m >= 0.80 and (tag_f is None or tag_m > tag_f + 0.15):
                    self.fusion_stats["veto_extra"] += 1
                    return "Man", max(0.9, tag_m)
            except Exception:
                self.errors += 1
        if label == "Woman":
            return label, conf
        # face model uncertain -> let the body tip it (recover missed women)
        body_ok = lh >= 0.55 and (tag_f is None or tag_f >= 0.55)
        if p_fem >= 0.60 and body_ok:
            self.fusion_stats["woman_boost"] += 1
            return "Woman", max(0.80, min(0.99, p_fem + 0.25 * lh))
        if label == "Man":
            return label, conf
        return None, max(p_fem, conf)

    def _female_prob(self, crop_bgr: np.ndarray) -> float:
        """P(female) from the base model regardless of its threshold."""
        try:
            x = self.base._prep(crop_bgr)
            out = self.base.sess.run(None, {self.base.input_name: x})[0]
            logits = np.asarray(out).reshape(-1)[:2]
            e = np.exp(logits - logits.max())
            probs = e / e.sum()
            return float(probs[0])
        except Exception:
            self.errors += 1
            return 0.0

    @staticmethod
    def head_crop(frame_bgr: np.ndarray, face_box):
        return AnimeGenderClassifier.head_crop(frame_bgr, face_box)

    @staticmethod
    def face_to_character_box(face_box, W: int, H: int,
                              width_scale: float = 1.9,
                              height_scale: float = 3.4):
        return AnimeGenderClassifier.face_to_character_box(
            face_box, W, H, width_scale, height_scale)
