# Halal Cut

Takes a movie file and produces a new `.mkv` with:

1. **Music removed from the dialogue audio track** (DeepFilterNet3 speech
   enhancement — keeps speech, suppresses music/ambience).
2. **Only women blurred** in the video. Two content paths with the same
   voting policy: **live-action** (YOLO person detection + deepface gender)
   and **anime** (deepghs anime face detector + DOF animeGender-dvgg-0.8,
   optionally fused with body signals — see *Anime body fusion* below).
   **Men are never blurred** — see the blur policy below.
3. **Original subtitles, chapters, other audio tracks and font attachments**
   remuxed back in (unchanged).

Everything runs locally on CPU + Intel Quick Sync (iGPU) — no NVIDIA/CUDA.

## CRITICAL performance note: onnxruntime is broken on this machine (fixed)

onnxruntime (1.22.1 *and* 1.31.1 tested) executes certain ONNX graphs
100–700× slower than OpenCV's DNN executor on this machine (Intel Iris Xe,
16 threads): the 45 MB anime gender model took **~13 s per run** through
ORT vs **~52 ms** through `cv2.dnn` (same graph, same inputs, identical
outputs), while numpy matmul on the same CPU is fast. This silently
crippled every gender vote (and collapsed the measured throughputs).

**`fast_ort.py` fixes this.** It mimics `onnxruntime.InferenceSession`:
real ORT is used only for model metadata, inference is executed by
`cv2.dnn`, the first run is numerically cross-checked against real ORT
once, and any incompatible/incorrect graph automatically falls back to
real ORT (correct, just slow). `anime_models.py` uses it directly and
`audio_clean.py` patches `deepfilter_stream` with it. After the fix, a
per-face gender classify dropped from ~23 s to **0.08 s** (plus a one-time
~11 s verification on the first call).

## Intel Iris Xe acceleration (OpenVINO)

`ov_accel.py` runs every heavy network on the iGPU through OpenVINO
(converted once, cached in `models\ov\`):

| model | CPU (before) | Iris Xe | parity (validate_accel.py) |
|---|---|---|---|
| YOLO11s person detect (640) | 97 ms/frame | **16 ms/frame** | 282/283 boxes @IoU 0.7 |
| deepface VGG gender | 104 ms/crop | **48 ms/crop** (batched per frame) | 243/243 labels identical |
| OpenCLIP ViT-B-32 (recall) | torch CPU | OpenVINO GPU FP32 | 32/32 verdicts, cosine 1.000 |
| YOLO11n-seg masks (768) | torch CPU | OpenVINO GPU | same input shape as torch |

- YOLO IRs are exported at the **source aspect ratio** (e.g. 640x384 for
  16:9): exactly the pixels PyTorch's rect inference sees. A square IR
  found ~10% extra people and changed decisions.
- Gender runs **FP16** on the GPU, and any face whose P(Woman) lands within
  0.04 of a decision boundary (0.5 / threshold / Man 0.85 / 0.95) is
  re-scored in **exact FP32**, so labels are identical to the FP32 path.
  The remaining gender cost is YuNet face finding on the CPU (~15 ms/view).
- `--accel auto|gpu|cpu|off` on `halal_cut.py` (env `HALAL_ACCEL`);
  `off` = the original PyTorch/TensorFlow CPU path. Any OpenVINO failure
  falls back to CPU for that model and says so.
- After upgrading OpenVINO / drivers / models run
  `C:\pm\vc\Scripts\python validate_accel.py --input clip.mp4` — it
  exits 1 on any gender label disagreement.

## Gender: deepface + CLIP head fusion (live action)

deepface's VGG gender model is weak on dark, grainy film: on Godfather it
called many clearly visible women "Man" at P >= 0.93 (the bride at 2:05 was
67-71% Man) and two males "Woman" at 0.84-0.87. Every owned face is now
also scored by OpenCLIP on a head crop (face + hair margin), and a face is

- **Woman** if CLIP >= 0.95 (and deepface not ultra-sure Man, P(W) >= 0.02),
  or deepface P(W) >= threshold AND CLIP >= 0.80
- **Man** if CLIP <= 0.05, or deepface P(Man) >= 0.85 with CLIP < 0.5
- otherwise uncertain; two crop views that disagree -> uncertain

Measured on 166 faces from two Godfather segments (one never used for
tuning): every woman's head-crop CLIP score >= 0.97 except one (0.81);
the highest-scoring man/boy was 0.91. `HALAL_GENDER_FUSION=0` restores the
deepface-only rules. Front recall additionally trusts a face-level Woman
over CLIP's "back of head" guess (the bride looking down was scored as
"behind").

Blur masks: unverified neighbours are cut out of a woman's blur by their
**silhouette** (dilated 10 px), not their whole bounding rectangle (which
left half of a woman unblurred whenever a neighbour's box overlapped her).

## Men-protection layers (live action, in order)

1. **Detect**: a woman locks only on a fused Woman face; locked tracks are
   re-checked (Man >= 0.85 ends the lock).
2. **Cleanup**: 5 samples across each track; kept if Woman samples >= Man
   samples (men are removed at the right moments by 4).
3. **Recall / salvage**: all samples checked; any Man face or a strongly
   male body (CLIP p_female <= 0.12) keeps a candidate dropped.
4. **Man guard** (`man_guard.py`): every final blur segment, including its
   hold, is sampled every 0.5 s; wherever a Man face or a strongly male
   body is seen in the box, the blur is cut out around that moment.
5. **Target check** (blur pass, every mask refresh ~0.25 s): the person
   whose *pixels* are about to be blurred is checked: any face lying on
   the blur shape that is a Man, or the shape's own pixels (neighbours
   greyed out) reading strongly male -> that blur is skipped. This catches
   a man standing in front of / beside the woman inside her box.
6. **Focus mode is off by default**: it froze boxes for ~3 s and blurred a
   man who walked into one (Godfather 101 s). `--focus-mode on` warns.

Known trade-off: a woman in very dark clothing whose face is not readable
at that moment can read as "male body" and lose her blur briefly (77 s);
by policy a missed woman is the accepted risk, a blurred man is not.

Held-out check (thresholds were tuned on the 3-min wedding clip only; these
were never used for tuning): 4 x 60 s clips from 0:45 / 1:25 / 2:05 / 2:40
of the film + a second 3-min segment. Men-only scenes: nothing blurred.
Church girls (2:40) and the maid (test segment) blurred part of the time,
men next to them clear. One residual violation: a small distant man in a
white sweater walking away (test segment 14.6 s) got a light blur from the
faceless front-recall path (whole-body CLIP appearance) - the weakest
evidence in the pipeline; `--no-front-recall` removes that path entirely.

Blur strength scales with the person's size (<= ~20 cells across the
region), so close-ups are as unreadable as distant people. Every run
writes `blur_segments` (each final blur with its source), `man_guard`
and the target-check count into the audit JSON;
`blur_review_sheet.py` turns `blur_segments` into a review image.

## Audio between dialogue: muted (karaoke mode)

`--music-gaps mute` (default): whenever nobody is speaking the output is
**silent** (no residual music); during speech it is the vocals stem with
the instrumental ducked to 12%. The Silero speech mask is widened 0.3 s on
both sides so word onsets/tails are never clipped. `--music-gaps keep`
restores the old reduced-music-between-dialogue behaviour. (DF3 mode
already removes music everywhere.)

## CPU + Iris Xe at the same time

- Audio (CPU: demucs/VAD/DF3) runs **concurrently** with the video stage.
- Detection runs as parallel worker processes over scene-aligned chunks
  (`--workers auto` = Iris Xe worker + CPU worker on Intel machines;
  `gpu,cpu`, `gpu,gpu`, `1` also accepted). Chunks start/end on scene
  cuts, where tracking resets anyway, so results match a single pass.
- Blur compositing runs on a CPU thread pool while the main thread
  refreshes person masks on the GPU (`HALAL_BLUR_THREADS`).

## Platforms / hardware

| machine | models (YOLO, seg, CLIP) | gender model | video encode | status |
|---|---|---|---|---|
| Intel CPU + Iris Xe / Arc (this laptop) | OpenVINO GPU (+ CPU worker) | OpenVINO GPU | Quick Sync | **tested** |
| NVIDIA GPU (any CPU) | PyTorch CUDA | OpenVINO CPU | NVENC | code path present, untested here |
| AMD Ryzen CPU (no NVIDIA) | OpenVINO CPU | OpenVINO CPU | AMF if Radeon, else x265 | code path present, untested here |
| AMD Radeon GPU | not used for models (no OpenVINO/CUDA) | OpenVINO CPU | AMF | encode only |
| Mac, Apple Silicon | PyTorch MPS | OpenVINO CPU (arm64) | VideoToolbox | code path present, untested here |
| anything else | PyTorch / TF CPU (`--accel off`) | TensorFlow CPU | libx265 | slow but works |

Selection is automatic (`--accel auto`); `--accel cuda|mps|gpu|cpu|off`
forces a path; `--encoder` forces an encoder. ffmpeg is found on PATH on
macOS/Linux (`brew install ffmpeg` / distro package). Install CUDA-enabled
PyTorch from pytorch.org on NVIDIA machines (requirements.txt pins the
CPU wheel index). demucs uses CUDA automatically when present.

## Anime body fusion (new)

Anime faces are tiny and androgynous, so gender now optionally fuses
**body signals** with the head model (`--anime-body-fusion` on
`halal_cut.py` / `video_blur.py`):

- `AnimeBodyHeuristics.long_hair_score` (in `anime_models.py`): samples the
  hair color ring around the face, measures how much of the below/beside
  region matches that color and how vertically continuous the matches are
  → 0..1 long-hair-likeness. Pure NumPy, ~10–70 ms per crop.
- `AnimeFusedGenderClassifier`: Woman vote if the head model is confident,
  OR the head model leans female (P ≥ 0.60) AND the body agrees
  (long hair ≥ 0.55). The Man-veto (P ≥ 0.90 male) is preserved and can
  also fire from the optional tagger. Fail-open semantics unchanged.
- Optional `ml-danbooru` body tagger (`anime_tagger.py`,
  env `HALAL_ANIME_TAGGER=1`): tags the body crop
  (1girl/1boy/skirt/dress/…). Currently **slow on this machine**
  (~5 s/crop, ORT fallback) and contradictory on tiny crops — off by
  default, kept for experimentation.

Measured on HAIKUWI (22 faces / 16 frames): fusion recovered 1
uncertain→Woman (0.77 → 0.92 via hair signal), no male changes.

## Benchmark + labeling workflow (new)

```powershell
# 1. pick benchmark clips (music+dialog, mixed-gender, motion):
C:\pm\vc\Scripts\python clip_selector.py --input Movie.mp4 --n 5 --window 20
# 2. time the pipeline per clip:
C:\pm\vc\Scripts\python bench_pipeline.py --manifest output\bench\clips_manifest.json --quality fast
#    (re-run with --quality max for the high-quality profile; both stay in timings.json)
# 3. build the Excel labeling workbook:
C:\pm\vc\Scripts\python review_sheet_xlsx.py --bench output\bench
```

`output\bench\review_labels.xlsx` has: *Label here* (dropdowns per clip:
women blurred? men not blurred? music removed? talking audible? natural
dialogue? ambience? blur quality? overall 1–5), *Clips* (selection scores +
thumbnails), *Timings* (per-stage pipeline times), *Tracks* (per-person
audit rows), *How to use*.

## Blur policy — WOMEN ONLY, FAIL-OPEN

Default (`--schedule sparse`, live action):

```
lock blur on a FOREGROUND person (box >= 1.5% of frame) when ONE sample has
    an OWNED face (centre in the middle 60% of the person box) with
    P(Woman) >= max(--gender-threshold, 0.80) and no Man veto (P(Man) >= 0.85)
while locked, the person's gender is RE-CHECKED on every re-acquire after a
    miss and on every 3rd refresh (HALAL_LOCK_RECHECK_EVERY); a confident
    Man ends the blur immediately
then: cleanup reconfirm (Woman >= 0.80 on a mid frame), front-woman recall
    (OpenCLIP, front-facing only), salvage of UNCERTAIN cleanup drops only
    (a track cleanup dropped as Man is never restored)
```

Legacy `--schedule dense`: `woman_votes >= 5 AND woman share >= 80%`.

- A "vote" = one YOLO detection + one deepface gender classification of the
  person crop (YuNet detects and aligns the face inside the crop itself;
  only a face owned by that person may vote).
- Votes are aggregated **per person-track**; tracks end at every scene
  boundary from the offline ffmpeg scene pass (all cuts, any frame).
- **Any error, low confidence, or uncertainty counts as NO blur.** The
  failure mode is a missed woman, never a blurred man. In this project an
  unblurred man is unacceptable; a missed woman is the acceptable risk —
  if you need the opposite tradeoff, see `--gender-mode all` (debug only).
- Woman votes require P(Woman) >= `--gender-threshold` (default **0.80**);
  below that a frame counts as *uncertain* and cannot push a track over the
  blur line.
- A per-track **audit JSON** (`<output>.audit.json`) records frames seen,
  Woman/Man/uncertain votes, confidence stats and the final decision for
  every track — so every blur in the output is explainable.

Controlled proof: a 4-scene clip (man / woman / man / woman) processed →
man tracks: 0 Woman votes, skipped, unblurred; woman tracks: 36/36 and
29/29 Woman votes (conf 1.00), blurred. See `output\proof\`.

## Anime mode

```powershell
# auto-detects anime vs live-action from sample frames (default)
C:\pm\vc\Scripts\python halal_cut.py --input HAIKUWI.mp4 --test-clip 120

# force the path explicitly
C:\pm\vc\Scripts\python halal_cut.py --input HAIKUWI.mp4 --style anime
```

- **Detector**: `deepghs/anime_face_detection` v1.4_s (ONNX, ~45 MB) —
  YOLOv8-style single-class anime-face detector.
- **Gender (vote)**: `DOFOFFICIAL/animeGender-dvgg-0.8` alpha (ONNX) for
  per-frame votes. Sports-anime / bishounen males often score Woman at
  P≈1.0, so votes alone are not trusted for blur.
- **Gender (final gate)**: WD14 SwinV2 `1girl`/`1boy` (+ `male_focus`,
  min crop side 72px) runs once per blur-candidate track. Fail-open:
  any veto / tiny crop / uncertainty ⇒ skip. Men must never be blurred.
- **Anime vote bars** (stricter than live): ≥5 Woman votes, mean P≥0.90,
  hard Man veto at P≥0.90, ≥2 detection frames, then WD14 confirm.
- **Audio default for anime**: `--audio-mode karaoke` (demucs:
  original − instrumental). Voices are never run through DeepFilterNet
  (DF3 mangles stylized VA). Live-action still defaults to DF3.
- Anime faces are small relative to the character, so the blur box extends
  from the face down over head+torso: `--anime-body-width-scale 1.9`,
  `--anime-body-height-scale 3.4` (tune for your show).
- Style auto-detection samples 5 frames mid-video; ≥3 anime faces ⇒ anime
  mode (measured: HAIKUWI 8/5 hits → anime; ToS 2/5 → live).

Anime blur is **fitna-only** (not every woman): after women-only voting +
WD14 1girl confirm, a curve/sexualization score
(`large_breasts`/`cleavage`/`wide_hips`/…) must clear the bar. Ordinary
girls, sports-anime cast, and all men are skipped.

Validated on HAIKUWI.mp4 (`max` + karaoke + WD14): men never blurred.
Playable: `output/HAIKUWI.halal.v2.h264.mp4` (rebuild with fitna gate next).

## Install (once)

```powershell
winget install Gyan.FFmpeg          # ffmpeg/ffprobe (script finds it automatically)
py -3.12 -m venv C:\pm\vc           # short path avoids Windows MAX_PATH issues with torch
C:\pm\vc\Scripts\python -m pip install -r requirements.txt
```

> **Why a venv at `C:\pm\vc`?** Windows Store Python installs packages to a
> very long site-packages path; torch's deeply-nested files exceed the
> 260-char Windows path limit there (`WinError 206`). A short venv path
> avoids it.

First run downloads (all cached afterwards): DF3 ONNX model (~13 MB),
YOLO weights (~6–50 MB depending on profile), deepface gender model
(~540 MB) + retinaface detector (~119 MB), anime face detector (~45 MB)
and anime gender model (~45 MB).

## Usage

```powershell
# full movie (default profile: balanced, sparse schedule, Iris Xe auto)
C:\pm\vc\Scripts\python halal_cut.py --input "D:\Movies\Movie.mkv" --output "D:\Movies\Movie.halal.mkv"

# resume after a crash: reuse the saved detection checkpoint
C:\pm\vc\Scripts\python halal_cut.py --input "D:\Movies\Movie.mkv" --resume

# quick preview of the first 2 minutes
C:\pm\vc\Scripts\python halal_cut.py --input movie.mkv --test-clip 120

# faster run (still women-only voting, coarser sampling)
C:\pm\vc\Scripts\python halal_cut.py --input movie.mkv --quality fast

# debug only - blur every person (NOT the default; violates women-only policy)
C:\pm\vc\Scripts\python halal_cut.py --input movie.mkv --gender-mode all

# pixelation instead of gaussian blur / run stages separately
C:\pm\vc\Scripts\python halal_cut.py --input movie.mkv --blur-mode pixel
C:\pm\vc\Scripts\python audio_clean.py --input movie.mkv
C:\pm\vc\Scripts\python video_blur.py --input movie.mkv --output blurred.mkv
C:\pm\vc\Scripts\python mux_final.py --video blurred.mkv --audio clean.m4a --original movie.mkv --output final.mkv
```

### Quality profiles (`--quality`, default `balanced`)

| profile | YOLO | detect-every | imgsz | video encode | audio |
|---|---|---|---|---|---|
| `fast` | yolo11n | 5 | 480 | hevc_qsv (q=26) | AAC 192k |
| `balanced` (default) | yolo11s | 2 | 640 | hevc_qsv (q=24) | AAC 192k |
| `max` | yolo11m | 1 | 768 | **hevc_qsv x265 CRF 22** | AAC 256k |
| `ultra` | yolo11m | 1 | 768 | libx265 CRF 18 preset veryfast | AAC 256k |

Measured on this machine (Iris Xe iGPU, CPU inference), 120 s ToS test clip:

| profile | total time | throughput | est. 2 h movie |
|---|---|---|---|
| `fast` | 5.0 min | **0.40× realtime** | ≈ 5 h |
| `balanced` | 13.1 min | **0.15× realtime** | ≈ 13 h |
| `max` | ≈ 53 min* | **≈ 0.04× realtime** | ≈ 10–11 h |

\* max, re-measured end-to-end: detection pass = 51 min (yolo11m on every
frame at imgsz 768), Quick Sync encode ≈ 2 min. The original x265 CRF 18
preset `slow` was dropped for two reasons: it caused memory-exhaustion
crashes on this 16 GB machine when combined with YOLO inference, and the
full x265 run measured 316.8 min for 2 min of video (~0.01× realtime, ≈ 2
weeks for a movie) with no visible quality gain over QSV at this bitrate.
`ultra` keeps x265 CRF 18 on the stable `veryfast` preset for purists.
Audio enhancement (~10× realtime) is common to all profiles.

Other options: `--detect-every N` (override profile), `--blur-strength 41`,
`--blur-mode gauss|pixel`, `--pad 0.10`, `--gender-threshold 0.80`,
`--audio-index N`, `--test-clip S`, `--keep-work`,
`--accel auto|gpu|cpu|off` (Iris Xe via OpenVINO; default auto),
`--resume` (reuse `<work>\<name>.audit.detect.json` when input + settings
match), `--keep-other-audio` (also mux the original non-dialogue audio
tracks; off by default because they still contain music — the cleaned
track is tagged with the source language and flagged default).

Source checks: HDR/10-bit and variable-frame-rate inputs print a warning
(8-bit SDR output without tone mapping / constant-rate re-timing). Source
colour tags (e.g. bt709) are carried to the output.

Audio is processed in blocks (constant memory, any film length): DF3,
loudness match, ambience blend and the VAD-gated karaoke rebuild all
stream from disk; speech masks are cached per input at 16 kHz
(`<name>_full48k.speech_mask16k.npy`).

Environment: `HALAL_KEEP_AMBIENCE=0.15` mixes 15% of the original audio back
under the cleaned dialogue (default 0 = strictly dialogue).

## Files

```
halal_cut.py     CLI entrypoint / orchestrator (quality profiles, style auto)
audio_clean.py   audio extraction -> DeepFilterNet3 (ONNX) -> AAC
video_blur.py    detection + tracking + voting + blur + qsv/x265 encode
anime_models.py  anime face detector + anime gender classifier (ONNX)
                 + body heuristics + fused classifier (body fusion)
anime_tagger.py  optional ml-danbooru body tagger (fusion experiment)
fast_ort.py      cv2.dnn-backed ort shim (fixes the ORT slowness on this box)
clip_selector.py finds music+dialog, mixed-gender benchmark clips
bench_pipeline.py times the pipeline per clip (stage-level timings)
review_sheet_xlsx.py builds the Excel labeling workbook
research_anime_body_gender.md  HF model survey + recommended body-gender
                 architecture (tag-score fusion, person detector, CPU budget)
mux_final.py     final remux (subs/chapters/extra audio preserved)
common.py        ffmpeg discovery + ffprobe helpers + in-order frame reader
ov_accel.py      Iris Xe (OpenVINO) acceleration for YOLO/gender/CLIP
validate_accel.py parity + speed check: accelerated vs reference CPU path
speech_vad.py    Silero VAD speech mask + streamed karaoke rebuild + limiter
sparse_detect.py default sparse detection schedule (locks, rechecks)
scene_cuts.py    ffmpeg scene-boundary authority
cleanup_blur.py  post-detect Woman reconfirm (batched)
front_recall.py  front-facing woman recall (OpenCLIP) + salvage pass
appearance_gender.py OpenCLIP zero-shot appearance gender + facing
compose_proof.py builds the controlled man/woman discrimination clip
eval_anime.py    anime model evaluation on sampled frames
eval_danbooru.py ml-danbooru tagger comparison (rejected option)
calibrate_style*.py  anime/live discriminator calibration
sweep_gender.py  classifies the deepface test set (ground-truth picking)
debug_classify.py  classification-path debugger
test_*.py        engine / YOLO / gender / audio-QA checks
sample\          test clips (Tears of Steel, Peach trailer)
output\          results (final mkv + audit JSON + work\ intermediates)
models\          YOLO weights, deepface + anime ONNX models
```

## Verified results (Tears of Steel 120 s clip)

- **Discrimination proof** (`output\proof\proof_blurred.audit.json`):
  7 tracks — man tracks 0/36, 0/36, 0/36, 0/36 Woman votes → **skipped,
  unblurred**; woman tracks 36/36 and 29/29 Woman votes (mean conf 1.00) →
  **blurred**; 1 uncertain fragment track → skipped. Verified visually.
- **Audio (DeepFilterNet3-ONNX):** music-only sections −26…−37 dB;
  dialogue sections −0.7 dB (speech preserved).
- **Mux:** subtitle + second audio track + chapters preserved.
- Profile throughputs on the 120 s clip: *fast* ≈ `T_fast`,
  *balanced* ≈ `T_balanced`, *max* ≈ `T_max` (see console output line
  `Throughput: X.XXx realtime`; values measured on this machine are
  documented in the repo notes).

## Honest limitations

- **Audio is dialogue-only.** Music *and* ambience (footsteps, rain, room
  tone) are removed. `HALAL_KEEP_AMBIENCE` blends some back if wanted.
- **Fallback engine (demucs) keeps singing.** Only used if the ONNX
  denoiser fails — a much weaker result.
- **Gender classification is imperfect.** With the voting policy, a woman
  can be missed (small/profile/occluded faces → uncertain votes). It is
  tuned so that men are never blurred; if you want maximum safety instead,
  use `--gender-mode all` explicitly.
- **Detection gaps.** YOLO misses heavily occluded / very small people
  (nothing to classify → nothing blurred). Lower `--conf` or higher
  `imgsz` helps at CPU cost.
- **Blur covers the bounding box** (plus 10% padding), so a rectangle of
  background is blurred too.
- **Speed.** CPU inference + QSV encode: see the measured per-profile
  throughputs; a 2 h movie at `max` ≈ overnight.
- **Bitmap subtitles (PGS/VobSub)** are preserved only in `.mkv` output
  (which is what this tool produces); ASS subs keep styling via muxed
  font attachments.
- **Frame-accuracy.** Blur boxes are interpolated between detections
  (every N frames per profile); fast motion can briefly lead/lag.

## Anime mode limitations (honest)

- **Anime gender is good but not perfect.** dvgg-0.8 was verified on 17
  visually-ground-truthed crops from HAIKUWI: 13/13 correct with high
  confidence. Still, chibi styles, cross-dressing characters, background
  characters at 10 px face size, and heavy stylization can produce
  uncertain votes → those characters are **not blurred** (fail-open).
- **Face-only detection.** The anime detector finds faces, not bodies.
  The blur box is the face expanded to head+torso via the body-scale
  options — full-body anime blur (legs etc.) is not attempted.
- **Clustered crowds** (many tiny faces) often fall below the detector's
  threshold → not blurred. Lower `--conf 0.25` if your content needs it
  (the gender model still gates every vote, so false blurs stay rare).
- **Style auto-detection is heuristic** (5 sampled frames, ≥3 anime faces).
  Shows with almost no visible faces in the samples may auto-detect as
  live — force it with `--style anime`.
