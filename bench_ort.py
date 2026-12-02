"""Benchmark onnxruntime session configs for the anime gender model."""
import time

import numpy as np

MODEL = "models/anime/anime_gender_dvgg08_alpha.onnx"
x = np.random.rand(1, 3, 224, 224).astype(np.float32)

import onnxruntime as ort
print("ORT", ort.__version__, "| CPUs:", __import__("os").cpu_count(), flush=True)

sess0 = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
print("model input:", sess0.get_inputs()[0].name, sess0.get_inputs()[0].shape,
      "| output:", sess0.get_outputs()[0].name, sess0.get_outputs()[0].shape,
      flush=True)

configs = []
for threads in (None, 1, 2, 4, 8):
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = threads
    else:
        so.intra_op_num_threads = max(1, (__import__("os").cpu_count() or 4) // 2)
    for mode_name, mode in (("seq", ort.ExecutionMode.ORT_SEQUENTIAL),):
        so.execution_mode = mode
        configs.append((threads, mode_name, so))

for threads, mode_name, so in configs:
    try:
        sess = ort.InferenceSession(MODEL, so,
                                    providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        sess.run(None, {name: x})          # warmup
        t0 = time.perf_counter()
        for _ in range(3):
            sess.run(None, {name: x})
        dt = (time.perf_counter() - t0) / 3
        print(f"threads={threads!s:>4} mode={mode_name}: {dt*1000:8.1f} ms/run",
              flush=True)
    except Exception as e:
        print(f"threads={threads!s:>4} mode={mode_name}: FAILED {e}", flush=True)

print("BENCH_DONE", flush=True)
