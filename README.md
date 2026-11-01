# Halal Cut

Takes a movie file and produces a new `.mkv` with:

1. **Music removed from the dialogue audio track** (DeepFilterNet3 speech
   enhancement — keeps speech, suppresses music/ambience).
2. **Only women blurred** in the video. Two content paths with the same
   voting policy: **live-action** (YOLO person detection + deepface gender)
   and **anime** (deepghs anime face detector + DOF animeGender-dvgg-0.8).
   **Men are never blurred** — see the blur policy below.
3. **Original subtitles, chapters, other audio tracks and font attachments**
   remuxed back in (unchanged).

Everything runs locally on CPU + Intel Quick Sync (iGPU) — no NVIDIA/CUDA.

## Blur policy — WOMEN ONLY, FAIL-OPEN

```
blur a person ONLY if their track has
    woman_votes >= 3  AND  woman_votes / confident_votes >= 60%
```

- A "vote" = one YOLO detection + one deepface gender classification of the
  person crop (deepface detects and aligns the face inside the crop itself).
- Votes are aggregated **per person-track** (tracks are split at hard scene
  cuts via frame-difference detection, so one person's votes never bleed into
  another's).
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
- **Gender**: `DOFOFFICIAL/animeGender-dvgg-0.8` alpha (ONNX, ~45 MB) —
  binary female/male classifier purpose-built for anime head crops.
  It was chosen over an ml-danbooru tagger (`1girl`/`1boy` tags) which
  fired contradictory tags on the same test crops (e.g. one girl crop
  tagged `1boy` 0.78 vs `1girl` 0.56).
- Same women-only voting policy, thresholds and audit JSON as live-action.
- Anime faces are small relative to the character, so the blur box extends
  from the face down over head+torso: `--anime-body-width-scale 1.9`,
  `--anime-body-height-scale 3.4` (tune for your show).
- Style auto-detection samples 5 frames mid-video; ≥3 anime faces ⇒ anime
  mode (measured: HAIKUWI 8/5 hits → anime; ToS 2/5 → live).

Validated on HAIKUWI.mp4 (portrait anime, 2-min slice, `fast` profile):
92 tracks — 30 blurred (all Woman-majority, conf 0.85–1.00), 62 skipped
(incl. two Man-voted tracks 10/10 and 4/4 and 5 all-uncertain fragments),
0 classifier errors. Same scene contained a Man 10/10 track (unblurred)
next to Woman 10/10 tracks (blurred).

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
# full movie, maximum quality (default profile: max)
C:\pm\vc\Scripts\python halal_cut.py --input "D:\Movies\Movie.mkv" --output "D:\Movies\Movie.halal.mkv"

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

### Quality profiles (`--quality`, default `max`)

| profile | YOLO | detect-every | imgsz | video encode | audio |
|---|---|---|---|---|---|
| `fast` | yolo11n | 5 | 480 | hevc_qsv (q=26) | AAC 192k |
| `balanced` | yolo11s | 2 | 640 | hevc_qsv (q=24) | AAC 192k |
| `max` (default) | yolo11m | 1 | 768 | **hevc_qsv x265 CRF 22** | AAC 256k |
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
`--audio-index N`, `--test-clip S`, `--keep-work`.

Environment: `HALAL_KEEP_AMBIENCE=0.15` mixes 15% of the original audio back
under the cleaned dialogue (default 0 = strictly dialogue).

## Files

```
halal_cut.py     CLI entrypoint / orchestrator (quality profiles, style auto)
audio_clean.py   audio extraction -> DeepFilterNet3 (ONNX) -> AAC
video_blur.py    detection + tracking + voting + blur + qsv/x265 encode
anime_models.py  anime face detector + anime gender classifier (ONNX)
mux_final.py     final remux (subs/chapters/extra audio preserved)
common.py        ffmpeg discovery + ffprobe helpers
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
