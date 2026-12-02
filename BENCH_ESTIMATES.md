# Runtime estimates — 1 hour of source video

Measured on this laptop, then scaled. Sparse + balanced profile assumed
(live-action crowd-ish load like Godfather wedding FG). Men-never-blurred
policy unchanged.

## Measured hardware (this machine)

| Item | Value |
|---|---|
| CPU | 13th Gen Intel Core i5-13500H (12 cores / 16 threads) |
| GPU | Intel Iris Xe only (no CUDA; `torch.cuda.is_available() == False`) |
| RAM | 16 GB |
| Encode | hevc_qsv when available; else software |

YOLO runs on CPU/OpenVINO-ish ultralytics default here. DeepFace/YuNet and
demucs are **CPU-bound**. DF3 ONNX is fast via `fast_ort` (cv2.dnn).

## Measured anchors

| Run | Source | Wall | Notes |
|---|---|---|---|
| Wedding sparse 90s | Godfather wedding | **28.1 min** (~0.05× RT) | older sparse; detect-dominated |
| Wedding FG 180s + cleanup (2026-11-30) | Godfather wedding | **30.0 min** (~0.10× RT) | detect ~23.2 min, cleanup ~4.0 min, blur ~2.6 min |
| Bench live 20s (fast) | clip02 / clip04 | **~4–5 min** video stage | dense-ish gender load |
| Bench anime 20s (fast) | several | **~1–2 min** video | lighter |
| Blur encode | wedding 90s | **~40 s** (~55 fps) | QSV/CPU encode, not the bottleneck |
| Karaoke demucs | ~24 min ep (HAIKUWI) | ~1× realtime CPU | stems cacheable |
| DF3 ONNX | 20s bench | **~15–50 s** | usually << video |

Wedding FG 180s (412 blur tracks, 991 detects / 4319 frames, 6943 gender
calls) is the stress case: **gender (YuNet/DeepFace) dominates**.

### Rough stage split on this laptop (live sparse, women-heavy)

For **1 hour** of similar live content (extrapolated from 90s @ 28 min and
180s FG density):

| Stage | Share | ~Wall for 1 h source |
|---|---|---|
| Audio (DF3, live default) | small | **~5–15 min** |
| Audio (karaoke/demucs, no cache) | large if used | **~45–70 min** |
| Sparse detect + gender | **dominant** | **~8–14 h** |
| Cleanup reconfirm | moderate | **~0.5–1.5 h** (few hundred tracks) |
| Blur encode | small | **~15–25 min** |
| Mux | tiny | **<5 min** |

**Current laptop total (live sparse + DF3, women-heavy like wedding):** about
**10–16 hours per hour of video**. Male-heavy / sparse-empty scenes are much
faster (empty-skip). Anime sparse is typically faster than live FG crowds.

## 1-hour source estimates (wall clock)

Assumptions: sparse + balanced; live content with nontrivial woman density
(~wedding-like, not empty); DF3 audio (not full demucs); cleanup on; no stem
cache needed for DF3.

| Target | GPU role | Est. wall for 1 h source | Notes |
|---|---|---|---|
| **1. This laptop** (i5-13500H + Iris Xe, no CUDA) | Encode/QSV only | **10–16 h** | Gender+YOLO CPU-bound |
| **2. NVIDIA A1000** (laptop Quadro/RTX A1000 4–6 GB) | YOLO (+seg) GPU | **6–10 h** | Gender still CPU; YOLO ~2–4× faster |
| **3. RTX 2080** (8 GB desktop) | YOLO fast | **4.5–8 h** | Detect quicker; DeepFace still CPU |
| **4. GTX 1650** (4 GB) | YOLO modest | **7–12 h** | Better than Iris for YOLO; VRAM tight |
| **5. AMD RX 9070 16 GB** | YOLO if ROCm/DirectML works | **5–9 h** (if ORT/YOLO GPU OK) | **If** PyTorch/ORT GPU path is solid on Windows; otherwise ≈ CPU laptop |

### Bottleneck honesty

| Component | Device today | Scales with discrete GPU? |
|---|---|---|
| YOLO detect | CPU here | **Yes** — main GPU win |
| DeepFace / YuNet gender | **CPU** | **No** (unless replaced with GPU face model) |
| Cleanup reconfirm | **CPU** gender | **No** |
| demucs karaoke | **CPU** (forced in code) | Partially (demucs CUDA if enabled) |
| DF3 ONNX | CPU/cv2.dnn (fast) | Minor |
| Blur + HEVC | QSV / CUDA NVENC | Yes for encode; already small |

**Takeaway:** buying a mid GPU helps YOLO, but **hour-scale runs stay
gender-bound** until face/gender moves to a batched GPU model. Empty-skip
scenes finish far sooner than wedding crowds.

## How these numbers were derived

1. Wedding 90s → 28.1 min wall ⇒ ~18.7× slower than realtime on older sparse.
2. FG wedding is denser (991 detects / 180s) → use **12–16×** slower than RT
   as the live stress band on this laptop ⇒ **12–16 h / hour**.
3. GPU speedups applied mainly to the YOLO fraction (~20–35% of detect time);
   gender fraction (~65–80%) unchanged → A1000/2080/1650/9070 bands above.
4. Audio DF3 treated as ≤15 min/hour; karaoke without cache can add ~1 h.

Re-measure after major detector changes; numbers are order-of-magnitude for
planning, not SLAs.
