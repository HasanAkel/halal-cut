# Halal Cut — speed optimizations & drawbacks

Default schedule is **sparse** (scene-aware). Men-never-blurred still wins
over recall: false positives (blurring a man) are treated as critical;
missing a woman / low-fitna figure is acceptable.

## What “sparse” does

1. **Scene cuts** (64×64 gray thumb diff) force a fresh detect.
2. If a sample finds **no** blur-worthy woman → **skip ~2 seconds** before
   the next detect (thumbs still cheaply scanned for the next cut).
3. If a blur-worthy woman **is** found → re-sample about every **0.5 s**,
   and **reuse the same blur box** between samples when the ROI barely
   moved (patch MAD). No per-frame YOLO/gender.
4. Anime blur still requires **WD14 fitna** (curves) after woman confirm.
5. Default quality profile is **`balanced`**, not `max`.

## Drawbacks (read these)

| Optimization | Speed gain | Risk / drawback |
|---|---|---|
| Skip 1 s when no woman (live; was 2 s) | Still big on male-heavy scenes | A woman who appears mid-skip window can be **missed until the next sample or cut** (false negative). |
| Locked-track recheck every **2.5 s** (was 0.5 s; `HALAL_ACTIVE_RESAMPLE_SEC` env) | ~5× fewer gender calls once a woman is locked | A woman who re-enters frame while others are locked waits for the next recheck / motion redetect / cut. Recheck window tuned for recall on wedding crowd scenes. |
| Live ±0.5 s segment pad, **clamped to scene** | Covers nearby frames around a Woman hit | Soft dissolves may still look early/late; hard cuts no longer bleed blur into the previous shot. |
| Post-detect **cleanup** (default on) | Drops junk / uncertain / Man rechecks | Extra gender passes on blur tracks only; uncertain → **drop blur** (men protected). Use `--no-cleanup` to skip. |
| **VAD-gated karaoke** (`speech_vad.py`, default on; `HALAL_VAD_GATED=0` for legacy flat) | Dialogue now **kept** in speech regions (vocals stem + light ducked instrumental, loudness-matched); music-only regions keep full subtract | Speech/music transitions crossfade over ~0.4 s; if Silero misses low-SNR speech, that region falls back to the (milder) flat karaoke path — still better than the old always-subtract. |
| **Behind/appearance recall** (`behind_recall.py` + `appearance_gender.py`, default on; `--no-behind-recall`) | Closes the no-face hole: back-of-head women now blurred via OpenCLIP zero-shot (batched) + hair/skirt heuristics | Any male-leaning or ambiguous CLIP vote skips the group (men never blurred); single-vote groups need score ≥ 0.70. CLIP weights ~600 MB, cached in `models/openclip`. |
| **Blur alpha ramp** (~0.35 s fade in/out) + **EMA box smoothing** + **0.5 s hold** (`video_blur.py` constants) | No hard blur on/off pops; boxes stop jittering between samples | Hold extends blur ≤ 0.5 s after a person leaves (hysteresis, usually covered by pad anyway). |
| **Stronger default blur** (kernel 71 + grain-matched box max-mix; `--blur-strength`) | Content truly unreadable, no sharp-edge banding on grain | Slightly heavier per-frame blur cost (still far under encode cost). |
| **Focus mode** (`--focus-mode auto\|on\|off`, default auto) | In crowd windows (≥ 6 simultaneous blur tracks) EVERY person except the 3 largest principals is blurred wholesale — kills the flicker of briefly-detected background women | More of the frame blurred in dense crowds; auto only triggers in true crowd windows, report is written to the audit JSON. |
| Detect only on samples, not every frame | ~10–50× fewer model calls | Short flashes of fitna (<~0.5–2 s) can be **missed**. |
| Reuse blur box when motion is low | Almost free blur continuity | Fast motion / another person entering the box can leave blur **slightly wrong** until the next sample; we force redetect if ROI motion is high. |
| Scene-cut thumb threshold | Cheap shot boundaries | Soft dissolves / whip pans may **not** count as cuts → slightly stale boxes across a soft transition. |
| Single strong sample + WD14 fitna (anime) instead of 5-frame voting | Matches sparse sampling | One bad WD14 miss → **no blur** (OK per policy). One bad WD14 false girl+fitna → blur (mitigated by man-veto tags + fitna bar). |
| `balanced` default (smaller YOLO, every-2 legacy unused in sparse) | Faster than `max` | Tiny / far faces harder to detect. `max/ultra` set robustness-first env defaults (longer lock hold, 0.35 s FG recheck). |
| Live: only **foreground** people gendered (area ≥1.5%, max 12 largest) | Big on crowd shots | Background women intentionally skipped; FG no-face persons now go to behind-recall instead of being dropped silently. |
| Live: YuNet upper-body gender (skip Man ignored) | Catches FG women on film grain at ~0.3s/crop | Profile / occluded faces YuNet misses stay unblurred **unless** behind-recall's appearance check accepts them. |
| Live: **1** strong FG Woman hit locks blur | Catches brief FG appearances | Relies on face-aligned Man veto to block male FPs. |
| Karaoke/demucs still ~1× realtime on CPU | Unchanged | Audio can still dominate short videos; cache stems. VAD gating + loudness match keeps speech louder than music in speech regions. |
| DF3 path loudness-matches to original | Dialogue not crushed after enhance | Music scenes: residual may be louder; still dialogue-first. |

## What we will not sacrifice

- **Men must not be blurred.** Man veto / WD14 `1boy` / `male_focus` still skip.
- Uncertainty → **skip blur** (fail-open for men).
- Anime: ordinary girls without curve/fitna tags stay unblurred.
