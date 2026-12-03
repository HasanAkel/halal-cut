"""Intel iGPU (Iris Xe) acceleration via OpenVINO, with automatic fallback.

Every heavy network in the pipeline goes through here:

  * YOLO person detector + YOLO-seg person masks   -> OpenVINO IR on GPU
  * deepface VGG gender model (TF/Keras)            -> OpenVINO IR on GPU,
                                                       batched per frame
  * OpenCLIP ViT-B-32 image encoder (front recall)  -> OpenVINO IR on GPU

Models are converted ONCE and cached under models/ov/ (conversion takes
seconds to a minute; every later run loads the IR directly).

Device selection: env HALAL_ACCEL
  auto (default) : GPU if OpenVINO sees one, else OpenVINO CPU
  gpu | cpu      : force that OpenVINO device
  off            : legacy path (PyTorch / TensorFlow on CPU, no OpenVINO)

Any conversion/compile/runtime failure falls back to the legacy CPU path
for that model and prints why (the pipeline never dies on acceleration).

Numerics: GPU inference runs in FP32 (or FP16 with exact FP32 re-scoring
near the 0.80/0.85 thresholds) for the gender model, FP32 for CLIP (its
verdicts feed the male veto) and FP16 for YOLO (box noise only). Parity is
checked by validate_accel.py.
"""
from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path

import numpy as np

from common import MODELS_DIR

OV_DIR = MODELS_DIR / "ov"
_LOCK = threading.Lock()
_CORE = {"core": None}


def accel_mode() -> str:
    return os.environ.get("HALAL_ACCEL", "auto").strip().lower() or "auto"


def _core():
    if _CORE["core"] is None:
        import openvino as ov
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(OV_DIR / "kernel_cache")})
        _CORE["core"] = core
    return _CORE["core"]


def ov_device() -> str | None:
    """OpenVINO device name to use, or None for the legacy (no-OV) path."""
    mode = accel_mode()
    if mode == "off":
        return None
    try:
        devs = _core().available_devices
    except Exception as e:  # openvino missing / broken
        print(f"[accel] OpenVINO unavailable ({type(e).__name__}: {e}) "
              f"-> legacy CPU path")
        return None
    if mode in ("cpu", "cuda", "mps"):
        return "CPU"
    if mode == "gpu":
        return "GPU" if any(d.startswith("GPU") for d in devs) else "CPU"
    return "GPU" if any(d.startswith("GPU") for d in devs) else "CPU"


_TORCH_DEV = {"dev": "unset"}


def torch_device() -> str | None:
    """PyTorch GPU for YOLO / YOLO-seg / CLIP on non-Intel machines:
    'cuda:0' (NVIDIA) or 'mps' (Apple Silicon), else None.

    HALAL_ACCEL=auto prefers a CUDA/MPS GPU over OpenVINO (a discrete GPU
    beats an iGPU); cuda / mps force it; gpu / cpu / off never use it. The
    gender model always stays on OpenVINO (Intel GPU, or the CPU of any
    x86 / Apple-Silicon machine) with TensorFlow as the last fallback."""
    if _TORCH_DEV["dev"] != "unset":
        return _TORCH_DEV["dev"]
    mode = accel_mode()
    dev = None
    if mode in ("auto", "cuda", "mps"):
        try:
            import torch
            if mode in ("auto", "cuda") and torch.cuda.is_available():
                dev = "cuda:0"
            elif mode in ("auto", "mps") and getattr(
                    torch.backends, "mps", None) is not None                     and torch.backends.mps.is_available():
                dev = "mps"
        except Exception:
            dev = None
    _TORCH_DEV["dev"] = dev
    return dev


def describe() -> str:
    t = torch_device()
    d = ov_device()
    if t is not None:
        return (f"PyTorch {t} (YOLO/CLIP) + OpenVINO {d or 'off'} (gender)")
    if d is None:
        return "legacy CPU (OpenVINO off)"
    try:
        return f"OpenVINO {d} ({_core().get_property(d, 'FULL_DEVICE_NAME')})"
    except Exception:
        return f"OpenVINO {d}"


# --------------------------------------------------------------------- YOLO

def rect_shape(imgsz: int, W: int, H: int, stride: int = 32) -> tuple[int, int]:
    """(h, w) network input that PyTorch rect inference uses for a W x H
    frame at `imgsz` (long side = imgsz, short side padded to stride).
    Exporting the IR at exactly this shape makes the iGPU see the same
    pixels as the CPU path (a square 640x640 IR padded 16:9 frames and found
    ~10% more people than the reference detector)."""
    import math
    r = imgsz / max(W, H)
    h = int(math.ceil(H * r / stride) * stride)
    w = int(math.ceil(W * r / stride) * stride)
    return (min(h, imgsz), min(w, imgsz))


def yolo_torch(weights: str, task: str = "detect", device: str = "cpu"):
    """PyTorch YOLO: CPU (legacy reference) or a CUDA / MPS GPU."""
    from ultralytics import YOLO
    src = MODELS_DIR / weights
    return YOLO(str(src) if src.is_file() else weights, task=task), device


def yolo(weights: str, imgsz, task: str = "detect"):
    """Return (ultralytics model, predict device string).

    `imgsz`: int (square) or (h, w). OpenVINO export is cached per
    (weights, shape) because the IR is built for a fixed input size."""
    from ultralytics import YOLO

    src = MODELS_DIR / weights
    dev = ov_device()
    if dev is None:
        return YOLO(str(src) if src.is_file() else weights, task=task), "cpu"
    stem = Path(weights).stem
    shp = (imgsz, imgsz) if isinstance(imgsz, int) else tuple(imgsz)
    out_dir = OV_DIR / f"{stem}_{shp[0]}x{shp[1]}_openvino_model"
    try:
        with _LOCK:
            if not (out_dir / "metadata.yaml").is_file():
                print(f"[accel] exporting {weights} @ {imgsz} to OpenVINO "
                      f"(one-time)...")
                base = YOLO(str(src) if src.is_file() else weights)
                exported = Path(base.export(format="openvino", imgsz=list(shp),
                                            half=True, dynamic=False,
                                            verbose=False))
                OV_DIR.mkdir(parents=True, exist_ok=True)
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                shutil.move(str(exported), str(out_dir))
        return YOLO(str(out_dir), task=task), f"intel:{dev.lower()}"
    except Exception as e:
        print(f"[accel] YOLO OpenVINO path failed ({type(e).__name__}: {e}) "
              f"-> PyTorch CPU")
        return YOLO(str(src) if src.is_file() else weights, task=task), "cpu"


# ------------------------------------------------------- batched OV runner

class OVBatched:
    """Static-shape OpenVINO model compiled for batch 1 and batch `big`.

    Static shapes are much faster than dynamic ones on the iGPU; inputs are
    split into full `big` batches plus singles (a remainder > big/2 is
    padded up to one more big batch)."""

    def __init__(self, ov_model, device: str, big: int, fp32: bool):
        """`ov_model`: one model (reshaped to batch 1 and `big`) or a dict
        {1: model_b1, big: model_bbig} of models already built per batch
        size (for graphs whose batch dim cannot be reshaped, e.g. ViT)."""
        import openvino as ov
        core = _core()
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if device.startswith("GPU"):
            cfg["INFERENCE_PRECISION_HINT"] = "f32" if fp32 else "f16"
        self.big = big
        self.device = device
        self.compiled = {}
        for b in (1, big):
            if isinstance(ov_model, dict):
                m = ov_model[b]
            else:
                m = ov_model.clone()
                shape = list(m.input(0).get_partial_shape())
                s = [b] + [int(d.get_length()) for d in shape[1:]]
                m.reshape({m.input(0).any_name: ov.PartialShape(s)})
            self.compiled[b] = core.compile_model(m, device, cfg)
        self._lock = threading.Lock()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        n = len(x)
        outs = []
        i = 0
        with self._lock:
            while i < n:
                rest = n - i
                if rest >= self.big or rest > self.big // 2:
                    chunk = x[i:i + self.big]
                    k = len(chunk)
                    if k < self.big:
                        pad = np.zeros((self.big - k,) + chunk.shape[1:],
                                       np.float32)
                        chunk = np.concatenate([chunk, pad])
                    r = self.compiled[self.big](chunk)[0]
                    outs.append(np.asarray(r)[:k])
                    i += k
                else:
                    r = self.compiled[1](x[i:i + 1])[0]
                    outs.append(np.asarray(r))
                    i += 1
        return np.concatenate(outs) if outs else np.zeros((0,))


# ------------------------------------------------------------- gender (VGG)

_GENDER: dict = {"runner": None, "tf": None}

# FP16 on the iGPU is ~4.5x faster than FP32 but moves P by up to ~0.02.
# Every face whose FP16 P(Woman) lands within this margin of a decision
# boundary is re-scored in exact FP32, so labels match the FP32 path.
GENDER_EXACT_MARGIN = 0.04


def _gender_tf_client():
    if _GENDER["tf"] is None:
        from deepface.modules import modeling
        _GENDER["tf"] = modeling.build_model(task="facial_attribute",
                                             model_name="Gender")
    return _GENDER["tf"]


class GenderRunner:
    """faces(N,224,224,3 BGR 0..1), boundaries on P(Woman) -> probs (N,2)
    [Woman, Man]. Fast pass (FP16 GPU) + exact FP32 re-score near
    boundaries; TensorFlow CPU when OpenVINO is unavailable."""

    def __init__(self):
        self.fast = self.exact = None
        self.tf = None
        self.n_fast = self.n_exact = 0
        dev = ov_device()
        if dev is not None:
            try:
                import openvino as ov
                xml = OV_DIR / "deepface_gender.xml"
                if not xml.is_file():
                    print("[accel] converting deepface gender model to "
                          "OpenVINO (one-time)...")
                    om = ov.convert_model(_gender_tf_client().model)
                    OV_DIR.mkdir(parents=True, exist_ok=True)
                    ov.save_model(om, str(xml), compress_to_fp16=False)
                om = _core().read_model(str(xml))
                self.exact = OVBatched(om, dev, big=8, fp32=True)
                if dev.startswith("GPU"):
                    self.fast = OVBatched(om, dev, big=16, fp32=False)
                print(f"[accel] gender model on OpenVINO {dev} "
                      f"({'FP16 + exact FP32 near thresholds' if self.fast else 'FP32'}, batched)")
            except Exception as e:
                print(f"[accel] gender OpenVINO path failed "
                      f"({type(e).__name__}: {e}) -> TensorFlow CPU")
                self.fast = self.exact = None
        if self.exact is None:
            self.tf = _gender_tf_client()

    def __call__(self, faces: np.ndarray,
                 boundaries: tuple[float, ...] = ()) -> np.ndarray:
        if len(faces) == 0:
            return np.zeros((0, 2), np.float32)
        if self.tf is not None:
            return np.stack([np.asarray(self.tf.predict(f)).reshape(-1)[:2]
                             for f in faces]).astype(np.float32)
        if self.fast is None:
            self.n_exact += len(faces)
            return np.asarray(self.exact(faces), np.float32)[:, :2]
        p = np.asarray(self.fast(faces), np.float32)[:, :2].copy()
        pw = p[:, 0]
        near = np.zeros(len(p), bool)
        for b in boundaries:
            near |= np.abs(pw - b) < GENDER_EXACT_MARGIN
        idx = np.nonzero(near)[0]
        if len(idx):
            p[idx] = np.asarray(self.exact(faces[idx]), np.float32)[:, :2]
        self.n_fast += len(p) - len(idx)
        self.n_exact += len(idx)
        return p


def gender_runner() -> GenderRunner:
    if _GENDER["runner"] is None:
        with _LOCK:
            if _GENDER["runner"] is None:
                _GENDER["runner"] = GenderRunner()
    return _GENDER["runner"]


# ------------------------------------------------------------------- CLIP

_CLIP: dict = {"runner": None}


def clip_image_runner(visual_module):
    """Callable x(N,3,224,224) -> embeddings (N,D) for open_clip .visual,
    or None when OpenVINO is unavailable (caller keeps torch)."""
    if _CLIP["runner"] is not None:
        return _CLIP["runner"] or None
    with _LOCK:
        if _CLIP["runner"] is not None:
            return _CLIP["runner"] or None
        dev = ov_device()
        if dev is None or torch_device() is not None:
            _CLIP["runner"] = False     # torch GPU (CUDA/MPS) or legacy CPU
            return None
        try:
            import openvino as ov
            import torch
            big = 16
            models = {}
            for b in (1, big):
                # ViT reshapes with traced batch constants: convert one IR
                # per batch size instead of reshaping a single IR
                xml = OV_DIR / f"openclip_vitb32_visual_fp32_b{b}.xml"
                if not xml.is_file():
                    print(f"[accel] converting OpenCLIP image encoder "
                          f"(batch {b}) to OpenVINO (one-time)...")
                    visual_module.eval()
                    with torch.no_grad():
                        om = ov.convert_model(
                            visual_module,
                            example_input=torch.zeros(b, 3, 224, 224),
                            input=[(b, 3, 224, 224)])
                    OV_DIR.mkdir(parents=True, exist_ok=True)
                    ov.save_model(om, str(xml), compress_to_fp16=False)
                models[b] = _core().read_model(str(xml))
            # FP32: CLIP verdicts feed the male-veto rule; FP16 flipped some
            r = OVBatched(models, dev, big=big, fp32=True)
            _CLIP["runner"] = r
            print(f"[accel] OpenCLIP image encoder on OpenVINO {dev}")
            return r
        except Exception as e:
            print(f"[accel] CLIP OpenVINO path failed "
                  f"({type(e).__name__}: {e}) -> PyTorch CPU")
            _CLIP["runner"] = False
            return None
