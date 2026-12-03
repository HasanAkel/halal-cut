"""Appearance-based gender check for people whose face is not visible.

Covers the recall hole: a LARGE foreground person is detected by YOLO but
YuNet finds no face (seen from behind / profile / hair covering). Gender
therefore stays "uncertain" and the blur is skipped — even when the person
is obviously a woman seen from behind.

Two independent signals, combined:

1. OpenCLIP ViT-B-32 (laion2b) zero-shot on the UPPER-BODY crop:
     "a photo of a woman seen from behind" / "... a man seen from behind"
   plus hair-length and dress/skirt prompt pairs. Crops are encoded in
   BATCHES (one forward pass per ~64 crops) so reviewing hundreds of
   candidates costs seconds, not minutes.
2. Color/shape heuristics on the crop (independent of the network):
     * long-hair coverage: dark low-saturation pixels down the shoulder
       sides reaching the lower half of the upper crop
     * skirt/dress shape: lower-body silhouette wider than the shoulders

Men protection (inviolable):
  * tracks whose faces were classified Man (>= 0.85) never reach this module
  * CLIP male-leaning verdict -> SKIP (recorded in audit)
  * ambiguous (within margin) -> SKIP — uncertainty never blurs

Weights cached under models/openclip (downloaded once, ~600 MB).
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"
CLIP_CACHE = MODELS_DIR / "openclip"
FEMALE_MARGIN = float(os.environ.get("HALCLIP_MARGIN", "0.12"))
FEMALE_THRESH = float(os.environ.get("HALCLIP_THRESH", "0.62"))

_MODEL = {"model": None, "preprocess": None, "tok": None}
_TEXT_EMB = None   # cached normalized text embeddings (torch tensor 6x512)

PROMPT_SETS: list[tuple[str, list[str]]] = [
    ("behind", ["a photo of a woman seen from behind",
                "a photo of a man seen from behind"]),
    ("hair", ["a person with long hair",
              "a person with short hair"]),
    ("dress", ["a person wearing a dress or skirt",
               "a person wearing trousers or a suit"]),
]


def _lazy_clip():
    if _MODEL["model"] is not None:
        return _MODEL["model"], _MODEL["preprocess"], _MODEL["tok"]
    import open_clip
    import torch
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", cache_dir=str(CLIP_CACHE))
    tok = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    import ov_accel
    dev = ov_accel.torch_device()          # NVIDIA CUDA / Apple MPS
    if dev is not None:
        model = model.to(dev)
    _MODEL.update(model=model, preprocess=preprocess, tok=tok, dev=dev or "cpu")
    return model, preprocess, tok


def _dev() -> str:
    return _MODEL.get("dev") or "cpu"


def _encode_text(model, tok, prompts):
    """Normalized text embeddings, returned on the CPU."""
    et = model.encode_text(tok(prompts).to(_dev()))
    return (et / et.norm(dim=-1, keepdim=True)).float().cpu()


def _text_embeddings():
    global _TEXT_EMB
    if _TEXT_EMB is not None:
        return _TEXT_EMB
    import torch
    model, _pp, tok = _lazy_clip()
    rows = []
    with torch.no_grad():
        for _name, prompts in PROMPT_SETS:
            rows.append(_encode_text(model, tok, prompts))
    _TEXT_EMB = torch.cat(rows, dim=0)   # (3*2, dim): [f0,m0,f1,m1,f2,m2]
    return _TEXT_EMB


def upper_body_crop(crop_bgr: np.ndarray, head_frac: float = 0.62) -> np.ndarray:
    """Upper ~62% of a person crop (head + shoulders + hair), where the
    from-behind signal lives."""
    h = crop_bgr.shape[0]
    if h < 8:
        return crop_bgr
    return crop_bgr[: max(8, int(h * head_frac)), :]


def hair_heuristics(crop_bgr: np.ndarray) -> dict:
    """Long-hair / dress-shape cues. Returns score dict (all 0..1)."""
    out = {"long_hair": 0.0, "skirt_shape": 0.0}
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 40 or crop_bgr.shape[1] < 30:
        return out
    img = crop_bgr.astype(np.float32)
    H, W = img.shape[:2]
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)

    # hair-like: dark, low-saturation pixels on both shoulder sides
    dark = (L < 90).astype(np.float32)
    side_l = dark[:, : max(1, W // 5)]
    side_r = dark[:, -max(1, W // 5):]
    lower_half_dark = np.concatenate([side_l[side_l.shape[0] // 2:, :],
                                      side_r[side_r.shape[0] // 2:, :]])
    upper_half_dark = np.concatenate([side_l[:side_l.shape[0] // 2, :],
                                      side_r[:side_r.shape[0] // 2, :]])
    ld = float(lower_half_dark.mean())
    ud = float(upper_half_dark.mean())
    if ud > 0.05:
        out["long_hair"] = float(np.clip((ld / max(ud, 1e-3) - 0.6) / 1.6, 0, 1))
    # skirt/dress: silhouette widens toward the bottom of the full crop
    body = (img.mean(axis=2) < 200).astype(np.float32)  # non-background-ish
    if body.mean() > 0.2:
        w_top = body[: H // 3, :].sum(axis=0)
        w_bot = body[-H // 4:, :].sum(axis=0)
        span_t = float((w_top > w_top.max() * 0.25).sum())
        span_b = float((w_bot > w_bot.max() * 0.25).sum())
        if span_t > 2:
            out["skirt_shape"] = float(np.clip((span_b / span_t - 1.0) / 0.8, 0, 1))
    return out


_FACE_TEXT = None
FACE_PROMPTS = ["a photo of a woman's face", "a photo of a man's face",
                "a close-up photo of a woman", "a close-up photo of a man"]


def face_woman_scores(heads_bgr: list[np.ndarray]) -> list[float]:
    """P(woman) per HEAD crop (face + ~60% margin incl. hair), zero-shot
    OpenCLIP. Measured on Godfather (166 faces, 2 segments): every woman
    >= 0.97 except one at 0.81; every man/boy <= 0.91 (all but one <= 0.73),
    while deepface VGG called many women 'Man' at >= 0.93 on this film."""
    import torch
    global _FACE_TEXT
    if not heads_bgr:
        return []
    model, _pp, tok = _lazy_clip()
    if _FACE_TEXT is None:
        with torch.no_grad():
            _FACE_TEXT = _encode_text(model, tok, FACE_PROMPTS)
    embs = encode_crops(heads_bgr, upper_body=False)
    with torch.no_grad():
        p = (100.0 * embs @ _FACE_TEXT.T).softmax(dim=-1)
    w = p[:, 0] + p[:, 2]
    return [float(v) for v in (w / p.sum(dim=-1)).tolist()]


def encode_crops(crops_bgr: list[np.ndarray], batch: int = 64,
                 upper_body: bool = True) -> object:
    """CLIP image embeddings for many crops (batched, normalized).

    Invalid/too-small crops get a zero embedding; the caller should filter
    verdicts for those (verdict_from_emb returns 'uncertain' for them).
    """
    import torch
    from PIL import Image as PILImage
    import ov_accel
    model, preprocess, _tok = _lazy_clip()
    # image tower on the Iris Xe via OpenVINO when available (text prompts
    # stay on torch: they are encoded once and cached)
    ov_run = ov_accel.clip_image_runner(model.visual)
    embs = []
    with torch.no_grad():
        for s0 in range(0, len(crops_bgr), batch):
            chunk = crops_bgr[s0:s0 + batch]
            ims = []
            for c in chunk:
                ub = upper_body_crop(c) if upper_body else c
                ims.append(preprocess(PILImage.fromarray(
                    cv2.cvtColor(ub, cv2.COLOR_BGR2RGB))))
            x = torch.stack(ims)
            if ov_run is not None:
                e = torch.from_numpy(np.asarray(ov_run(x.numpy()),
                                                dtype=np.float32))
            else:
                e = model.encode_image(x.to(_dev())).float()
            e = e / e.norm(dim=-1, keepdim=True)
            embs.append(e.cpu())
    return torch.cat(embs, dim=0) if embs else torch.zeros((0, 512))


def verdict_from_emb(emb, heur: dict) -> tuple[str, float, dict]:
    """Single-crop verdict from a normalized embedding + heuristic scores.

    Returns (verdict 'female'|'male'|'uncertain', combined_score, details).
    """
    import torch
    details: dict = {"heur": {k: round(float(v), 3) for k, v in heur.items()}}
    if emb is None or float(emb.norm()) < 0.5:
        details["error"] = "no embedding"
        return "uncertain", 0.0, details
    et = _text_embeddings()
    logits = (100.0 * emb[None, :] @ et.T).softmax(dim=-1)[0].tolist()
    pairs = [(logits[2 * i], logits[2 * i + 1])
             for i in range(len(PROMPT_SETS))]
    vf = float(np.mean([p[0] for p in pairs]))
    vm = float(np.mean([p[1] for p in pairs]))
    p_fem = vf / max(1e-6, vf + vm)
    details["clip"] = {name: [round(p[0], 3), round(p[1], 3)]
                       for (name, _pr), p in zip(PROMPT_SETS, pairs)}
    details["p_female"] = round(p_fem, 3)

    score = p_fem
    boost = (0.075 * heur.get("long_hair", 0.0)
             + 0.075 * heur.get("skirt_shape", 0.0))
    score = min(1.0, score + boost)
    details["score"] = round(score, 3)

    if p_fem < 0.5 - FEMALE_MARGIN * 0.5:
        details["verdict"] = "male-leaning clip"
        return "male", score, details
    if p_fem < 0.5 + FEMALE_MARGIN * 0.5:
        details["verdict"] = "ambiguous clip"
        return "uncertain", score, details
    if score >= FEMALE_THRESH:
        details["verdict"] = "female-leaning clip + cues"
        return "female", score, details
    details["verdict"] = "female-leaning but weak cues"
    return "uncertain", score, details


_FACING_EMB = None   # cached normalized text embeddings (front vs back)


def facing_scores(embs) -> list[float]:
    """P(facing camera) per crop embedding (0 = back of head, 1 = front).

    Zero-shot prompt pair; used by front_recall to enforce the user rule
    that back-of-head persons are NOT blurred while front-facing women
    whose faces YuNet missed ARE blurred.
    """
    import torch
    global _FACING_EMB
    model, _pp, tok = _lazy_clip()
    if _FACING_EMB is None:
        prompts = [
            "a photo of the back of a persons head",
            "a photo of a person facing the camera",
        ]
        with torch.no_grad():
            _FACING_EMB = _encode_text(model, tok, prompts)
    embs = torch.as_tensor(embs)
    if embs.ndim == 1:
        embs = embs[None, :]
    with torch.no_grad():
        logits = (100.0 * embs @ _FACING_EMB.T).softmax(dim=-1)
    return [float(v) for v in logits[:, 1].tolist()]


def classify_behind(crop_bgr: np.ndarray) -> tuple[str, float, dict]:
    """Single-crop convenience wrapper (encode + verdict)."""
    heur = hair_heuristics(upper_body_crop(crop_bgr))
    try:
        emb = encode_crops([crop_bgr])[0]
    except Exception as e:
        return "uncertain", 0.0, {"error": f"{type(e).__name__}: {e}"}
    return verdict_from_emb(emb, heur)


def audit_summary() -> dict:
    return {"engine": "openclip ViT-B-32 laion2b + hair/skirt heuristics",
            "female_margin": FEMALE_MARGIN, "female_thresh": FEMALE_THRESH}


if __name__ == "__main__":
    # tiny self-test on crops dropped in a folder
    import sys
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "output/work/wedding_probe")
    crops = []
    names = []
    for p in sorted(d.glob("*.jpg"))[:12]:
        img = cv2.imread(str(p))
        if img is not None:
            crops.append(img)
            names.append(p.name)
    heurs = [hair_heuristics(upper_body_crop(c)) for c in crops]
    embs = encode_crops(crops)
    for n, e, h in zip(names, embs, heurs):
        v, s, det = verdict_from_emb(e, h)
        print(f"{n:44s} {v:10s} {s:.3f} {det.get('clip', {})}")
