"""cv2.dnn-backed drop-in for onnxruntime inference on this machine.

WHY THIS EXISTS
onnxruntime (1.22.1 and 1.31.1 both tested) executes small ONNX models
100-700x slower than OpenCV's DNN executor on this machine (Intel Iris Xe,
16 threads): the 45 MB anime gender model takes ~13 s per run through ORT vs
~52 ms through cv2.dnn, while numpy matmul on the same CPU is fast. This is
an MLAS/threading pathology, not a hardware limit. It silently crippled
every gender vote and the DeepFilterNet3 audio stage.

WHAT THIS DOES
`Session` mimics onnxruntime.InferenceSession:
  * the REAL ort package is imported for metadata only (input/output names,
    shapes - construction is fast; the cost is per-run),
  * inference is executed with cv2.dnn (OpenCV's own CPU backend),
  * models cv2.dnn cannot load/run fall back to the real ort automatically
    (slow but correct).
`patch(module)` rebinds `module.ort` so third-party code that did
`import onnxruntime as ort` at import time (deepfilter_stream.model) runs on
the fast executor too:

    import deepfilter_stream.model as _dfm
    import fast_ort
    fast_ort.patch(_dfm)          # BEFORE creating DeepFilterModel(...)
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

import cv2

_real_ort = None
_real_lock = threading.Lock()


def _real():
    """Import the real onnxruntime once (metadata + fallback execution)."""
    global _real_ort
    if _real_ort is not None:
        return _real_ort
    with _real_lock:
        if _real_ort is not None:
            return _real_ort
        import importlib
        _real_ort = importlib.import_module("onnxruntime")
        return _real_ort


class SessionOptions:
    """Attribute holder mimicking ort.SessionOptions (cv2 ignores most)."""

    def __init__(self):
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self.execution_mode = 0
        self.graph_optimization_level = 99
        self.enable_mem_pattern = True
        self.log_severity_level = 3


class ExecutionMode:
    ORT_SEQUENTIAL = 0
    ORT_PARALLEL = 1


def set_num_threads(n: int) -> None:
    if n and n > 0:
        cv2.setNumThreads(int(n))


class Session:
    """ort-like session: real ort for metadata, cv2.dnn for execution.

    On the first successful cv2.dnn run the outputs are cross-checked ONCE
    against a real-ort run of the same inputs; any mismatch permanently
    reverts the session to real ort (slow but guaranteed correct)."""

    def __init__(self, path: str | Path, sess_options: SessionOptions | None = None,
                 providers: list | None = None):
        self.path = str(path)
        so = sess_options or SessionOptions()
        if so.intra_op_num_threads:
            set_num_threads(so.intra_op_num_threads)
        self._lock = threading.Lock()

        real = _real()
        # metadata session (construction is cheap; we never run on it unless
        # cv2.dnn turns out to be incompatible with this graph)
        self._meta = real.InferenceSession(
            self.path, providers=providers or ["CPUExecutionProvider"])
        self.input_names = [i.name for i in self._meta.get_inputs()]
        self.output_names = [o.name for o in self._meta.get_outputs()]

        self._cv_ok = False
        try:
            self.net = cv2.dnn.readNetFromONNX(self.path)
            self._cv_ok = True
        except Exception:
            self.net = None
        self._cv_verified = False

    # ------------------------------------------------------------------ api
    def get_inputs(self):
        return self._meta.get_inputs()

    def get_outputs(self):
        return self._meta.get_outputs()

    def run(self, output_names, feed_dict: dict, options=None) -> list:
        if self._cv_ok:
            try:
                with self._lock:
                    outs = self._run_cv(output_names, feed_dict)
                if not self._cv_verified:
                    outs = self._verify(outs, output_names, feed_dict)
                return outs
            except Exception:
                # graph unsupported (custom ops, bad import): fall back forever
                self._cv_ok = False
        return self._run_real(output_names, feed_dict)

    # ---------------------------------------------------------------- impl
    def _run_cv(self, output_names, feed_dict) -> list:
        for name, arr in feed_dict.items():
            self.net.setInput(np.ascontiguousarray(arr, dtype=np.float32),
                              name=name)
        names = list(output_names) if output_names else list(self.output_names)
        outs = self.net.forward(names)          # list, order == names
        return [np.asarray(o) for o in outs]

    def _verify(self, outs, output_names, feed_dict) -> list:
        """One-time numeric cross-check vs real ort; mismatch -> fallback."""
        try:
            ref = self._run_real(output_names, feed_dict)
            ok = len(ref) == len(outs) and all(
                ref[i].shape == outs[i].shape and np.allclose(
                    ref[i], outs[i], rtol=2e-2, atol=2e-3)
                for i in range(len(ref)))
        except Exception:
            ok = False
        if not ok:
            self._cv_ok = False
            return self._run_real(output_names, feed_dict)
        self._cv_verified = True
        return outs

    def _run_real(self, output_names, feed_dict) -> list:
        names = list(output_names) if output_names else list(self.output_names)
        return self._meta.run(names, dict(feed_dict))

    @property
    def uses_cv(self) -> bool:
        return self._cv_ok and self._cv_verified


def patch(module) -> None:
    """Rebind `module.ort` to this module (ort-like surface)."""
    setattr(module, "ort", _as_ort_like())


class InferenceSession(Session):
    """Alias so `ort.InferenceSession(path, sess_options=..., providers=...)`
    works exactly like Session(path, sess_options, providers)."""

    def __init__(self, path, sess_options=None, providers=None):
        super().__init__(path, sess_options, providers)


_ORT_LIKE = None


def _as_ort_like():
    global _ORT_LIKE
    if _ORT_LIKE is None:
        import sys
        _ORT_LIKE = sys.modules[__name__]
    return _ORT_LIKE
