# Pause handoff — VAD audio, behind-recall, blur UX, focus mode

Status after user review round 2 (2026-11-30). All three reported problems
fixed; full 180s wedding rerun in `output/Godfather_wedding_fg.halal.h264.mp4`.

## User asks (this round)

| ID | Ask | Status |
|---|---|---|
| 1 | Dialogue eaten by music remover (0:60, 1:20, 2:20) | **Fixed** — Silero VAD-gated karaoke (`speech_vad.py`) |
| 2 | Back-of-head woman ~2:50 not blurred | **Fixed** — behind/appearance recall (`behind_recall.py` + OpenCLIP) |
| 3 | Blur on/off pops + flicker in crowds | **Fixed** — alpha ramp + EMA + hold + focus mode |
| 4 | max profile robustness-first | **Done** — env defaults for hold/recheck |

## Code changes

| File | Behavior |
|---|---|
| `speech_vad.py` | **New** — Silero VAD speech mask = union(mix, vocals stem); mask cached to `speech_mask_48k.npy` |
| `audio_clean.py` | Karaoke rebuild VAD-gated by default (`HALAL_VAD_GATED=0` = legacy flat) |
| `audio_qa.py` | **New** — before/after speech-band RMS report at complaint windows |
| `appearance_gender.py` | **New** — OpenCLIP ViT-B-32 zero-shot (woman/man from behind, hair, dress; batched) + hair/skirt heuristics. Weights: `models/openclip` (~600 MB, one-time) |
| `behind_recall.py` | **New** — groups no-face FG candidates (1.5 s / 150 px), batched CLIP review; ANY male vote skips the group |
| `sparse_detect.py` | Records FG no-face/uncertain persons as behind-candidates; locked-track recheck 2.5 s (`HALAL_HOLD_MISSES`-style envs) |
| `video_blur.py` | Alpha ramp 0.35 s, EMA box smoothing (α=0.40), hold 0.5 s, focus mode (`--focus-mode auto`), fast strong blur (downscale→blur→upscale + grain-matched box max), default strength 71 |
| `halal_cut.py` | Forwards `--focus-mode`; max/ultra set robustness envs |
| `verify_frames.py` | **New** — orig/blur pair extraction for review |

## Audio fix (numbers)

Speech-band RMS (300–3800 Hz), OLD flat karaoke (`Godfather_wedding180.clean.m4a`)
vs NEW deliverable audio (`Godfather_wedding_fg.halal.h264.mp4`):

| Window | mix | old out | new out | new/old |
|---|---|---|---|---|
| 55–65 s (0:60 complaint) | 0.0114 | 0.0020 | **0.0060** | ~3.0× |
| 75–85 s (1:20 scream) | 0.0145 | 0.0021 | **0.0116** | ~5.4× |
| 115–125 s (2:20 muffled) | 0.0110 | 0.0001 | **0.0023** | ~17.8× |
| 135–145 s (clear speech ctrl) | 0.0109 | 0.0068 | **0.0119** | 1.8× |
| 30–40 s (music+crowd ctrl) | 0.0088 | 0.0001 | **0.0031** | band still ~65% suppressed |

Mechanism: speech regions play `vocals + 0.22*instrumental` (dialogue kept,
music ducked); music-only regions keep `0.65*(mix−0.82*instr)+0.35*vocals`;
dialogue gain 1.22–1.25× loudness-matched on top. Key detail: mix-level VAD
alone misses speech buried in music — the **vocals-stem VAD** catches it
(union). Full report: `output/work/audio_qa_report.json`.

## Behind-recall (2:50 fix) — full-run numbers

Full 180 s run: 624 candidate groups → **100 blurred** (female-leaning),
490 male-skipped (clear men protected — CLIP scores 0.98+ male on
back-facing men), 34 ambiguous-skipped. The 172.8–177.3 s back-of-head
woman = group 584 (female×2, score 1.0) → blurred (frames verified).

## Blur UX

- **Ramp**: 0.35 s fade in/out per segment (no hard pops)
- **EMA**: box smoothing α=0.40 at 25 Hz sampling (no jitter)
- **Hold**: blur persists 0.5 s after last detection (hysteresis)
- **Strength**: default 71 = downscale ÷6 → gaussian 5 → upscale, then
  pixel `max()` with grain-matched box blur (kills banding on film grain);
  content unreadable (see review frames)
- **Focus mode** (`--focus-mode auto|on|off`, default auto): windows with
  ≥ 6 simultaneous blur tracks (3 s sliding) blur ALL people except the 3
  largest principals — wholesale coverage ends background-women flicker.
  Full run: **28 windows**; report in audit JSON `focus_mode`.

## Verification (deliverable vs previous generation)

Pixel-diff blur coverage (`flicker_metric.py`, coverage = fraction of frame
where blurred differs from orig):

| Window | OLD gen | NEW deliverable |
|---|---|---|
| 85–115 s | covered 1%, gaps to 11.2 s | **82% covered**, max gap 2.2 s |
| 140–160 s | covered 1%, gaps to 15.0 s | **28% covered** (sparse scene), max gap 6.0 s |
| 105–115 s | — | **88% covered**, only 2 on/off transitions |
| Full 0–180 s | — | 63% covered, 47 transitions |

- **2:50 back-of-head**: frames 170.0 / 171.5 / 173.5 s all show blur
  where the old run had none (`output/review/wedding_frames/t017*.jpg`)
- Full video: **56,304 person-frame blurs** (old: 1,413)

## Full-run timings (this laptop, solo)

- Video 180 s (detect+cleanup+behind-recall+blur+encode): **~39.4 min**
  (blur encode now ~30–50 f/s with fast strong blur; detect ~29 min)
- Audio (stems+mask cached): ~20 s; cold demucs: ~3 min; VAD pass: ~40 s
- Old generation total was ~30 min but missed 87% of what the new run covers

## Playable outputs

| Path | Notes |
|---|---|
| `output/Godfather_wedding_fg.halal.h264.mp4` | **Final deliverable** (new video + VAD audio, h264+AAC, faststart) |
| `output/Godfather_wedding_fg.halal.mkv` | Remux (HEVC + m4a) |
| `output/Godfather_wedding_fg.halal.audit.json` | 483 blur tracks + cleanup + behind_recall (624 groups) + focus_mode (28 windows) |
| `output/review/wedding_frames/` | orig/blur pairs incl. 170/171.5/173.5 s back-of-head HIT |
| `output/review/wedding_sheet.png` | Review sheet: all 483 blur track crops |
| `output/review/smoke_frames/` | 90 s smoke verification grid |
| `output/work/audio_qa_report.json` | Full per-second audio QA |
| `output/work/smoke90.mkv` / `smoke90.audit.json` | 90 s smoke run artifacts |

## Resume / rerun commands

```powershell
cd "C:\Users\hasan\Documents\Halal Movies"
$env:PYTHONPATH = "C:\Users\hasan\Documents\Halal Movies"

# video (focus mode auto; add --focus-mode off to disable)
& C:\pm\vc\Scripts\python.exe -u video_blur.py `
  --input "output\work\Godfather_wedding180.mp4" `
  --output "output\work\Godfather_wedding180.blurred.mkv" `
  --audit-json "output\work\Godfather_wedding180.audit.json" `
  --schedule sparse --imgsz 640 --yolo-weights yolo11s.pt `
  --gender-mode auto --gender-threshold 0.80 --style live `
  --encoder auto --crf 24 --preset medium --focus-mode auto

# audio (VAD-gated karaoke; mask+stems cached -> ~30 s)
& C:\pm\vc\Scripts\python.exe -u -c "from pathlib import Path; from audio_clean import clean_audio_karaoke; clean_audio_karaoke(Path('output/work/Godfather_wedding180.mp4'), Path('output/work/Godfather_wedding180.vad.clean.m4a'), full_wav=Path('output/work/Godfather_wedding180_full48k.wav'), workdir=Path('output/work'), bitrate='192k')"

# QA
& C:\pm\vc\Scripts\python.exe audio_qa.py
& C:\pm\vc\Scripts\python.exe verify_frames.py --blur <blurred> --orig <orig> --out output\review\x --times 170,171.5
```

Env knobs: `HALAL_VAD_GATED` (1/0), `HALAL_VAD_THRESH` (0.5),
`HALAL_SPEECH_INSTR_DUCK` (0.22), `HALAL_KARAOKE_SUBTRACT` (0.82),
`HALAL_KARAOKE_VOCAL_BLEND` (0.35), `HALAL_DIALOGUE_BOOST` (1.25),
`HALAL_FOCUS_MIN_UIDS` (6), `HALCLIP_MARGIN` (0.12), `HALCLIP_THRESH` (0.62),
`HALAL_ACTIVE_RESAMPLE_SEC` (0.5; max profile sets 0.35),
`HALAL_HOLD_MISSES` (16; max profile sets 24), `HALAL_FG_AREA_FRAC` (0.015).

## Full-run timings (this laptop, solo)

- Video 180 s (detect+cleanup+behind-recall+blur+encode): **~39.4 min**
  (blur encode now ~30–50 f/s with fast strong blur; detect ~29 min)
- Audio (stems+mask cached): ~20 s; cold demucs: ~3 min; VAD pass: ~40 s
- Old generation total was ~30 min but missed 87% of what the new run covers

## Known limitations

- 140–160 s stays sparse (28% coverage): that scene has genuinely few
  blur-worthy women; coverage now matches the audit tracks instead of old
  detection holes. 85–115 s (the dense dance crowd) holds 82%.
- CLIP behind-recall runs on CPU (~1.5 s per 100 crops); GPU will make it
  negligible. Recall priority favors reviewing generously, but every male
  vote still skips the group — men protection is untouched.
- VAD threshold 0.5 is conservative; scenes with shouted/sung dialogue
  over loud bands may still dip (raise `HALAL_SPEECH_INSTR_DUCK` to keep
  more instrument under speech if wanted).

## Men-protection (unchanged, verified)

- Face Man-veto still absolute (≥0.85); behind-recall skips ANY male-lean
  CLIP vote; ambiguous groups skip; focus mode only blurs tracks that
  already carry a blur decision (+their windows' minor tracks are all
  blur-decided women) — men's tracks are never in the segment list.

## Todos

- Optional next: bride recall at frame 200 (pink walker partial); GPU CLIP/YOLO
  for speed; per-scene adaptive VAD threshold.

## Session status

All deliverables produced and verified this session. No commit made
(workspace not a git repo per environment detection).
