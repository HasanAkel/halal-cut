# Research: Anime Body-Focused Gender Classification (CPU-only, ONNX)

*Research date: 2026-11-27. Machine: Intel Iris Xe iGPU, no CUDA, 16 GB RAM, Python 3.12 venv at `C:\pm\vc`.*
*Project context: `video_blur.py` (two-pass detect→vote→blur, per-track voting, women-only fail-open policy) + `anime_models.py` (deepghs anime face detector + DOFOFFICIAL dvgg-0.8 head gender, both ONNX).*

---

## 0. TL;DR recommendation

There is **no purpose-built "anime body gender" classifier** on Hugging Face today. deepghs' own `anime_ch_sex`
model is currently **private/401** (checked Nov 2026), and the deepghs maintainer stated in
[imgutils issue #163](https://github.com/deepghs/imgutils/issues/163) (Aug 2025) that *"currently no reliable
gender prediction model for anime images"* exists. The practical state of the art is therefore:

> **Detect the body with an anime person detector, then score the body crop with a Danbooru tagger whose
> output includes `1girl` / `1boy` + body/clothing tags (`skirt`, `dress`, `long_hair`, `twintails`,
> `cleavage`, `wide_hips`, `pants`, `short_hair`, …), and combine the tag probabilities into a body-gender
> score that feeds the existing per-track vote pool as a second, independent vote stream.**

This fits the existing pipeline perfectly: votes are already aggregated per tracked person with
≥60%-majority + min-votes + man-veto rules (`TrackAudit.finalize()` in `video_blur.py`). A tagger is just
another classifier producing `("Woman"|"Man"|None, conf)` votes — same interface as
`AnimeGenderClassifier.classify()`.

**Important nuance found in this repo:** `eval_danbooru.py` + README record that ml-danbooru fired
*contradictory* tags (`1boy` 0.78 vs `1girl` 0.56) on the same girl **head** crop. That experiment fed the
tagger head crops. Danbooru taggers are trained on full illustrations — **the fix is to feed them BODY crops
(torso+legs), not head crops**, and to require several consistent votes per track instead of trusting one call.
This changes the earlier "rejected option" verdict into a "viable as body-vote source, calibrated per show".

---

## 1. Model candidates table

All models below are ONNX, no-auth downloads from Hugging Face, CPU-runnable via the project's existing
`onnxruntime` (CPUExecutionProvider) setup.

| # | What | HF repo / file | Size (download) | CPU speed (this hardware class) | Input → Output | Detects / Notes |
|---|------|----------------|-----------------|-------------------------------|----------------|-----------------|
| 1 | **Anime person (full-body) detector** | `deepghs/anime_person_detection` → `person_detect_v1.3_s/model.onnx` | **44.6 MB** (+ `threshold.json`) | ~120–180 ms/frame @ 640 (same YOLOv8-s FLOPs class as the face detector already in use) | 640×640 letterboxed RGB/255 → YOLO head `(5, N)`: cx, cy, w, h, score (same decode code as `AnimeFaceDetector.detect()`) | Single class `person`, **whole body incl. legs**. F1 0.86 @ conf 0.324. Variants: `v1.1_n` ~13 MB (3.0M params, F1 0.85), `v1.1_m` ~100 MB (F1 0.87). MIT license. |
| 2 | **ML-Danbooru tagger (primary body scorer)** | `deepghs/ml-danbooru-onnx` → `ml_caformer_m36_dec-5-97527.onnx` | **287 MB** | ~250–600 ms per 448×448 crop (set `intra_op_num_threads = 4` like `eval_danbooru.py`) | 448×448 RGB/255 (resize, no keep-ratio) → 12,547 sigmoid probs; labels from `tags.csv` (tag,root,pos,count) | All Danbooru **general tags**: `1girl`, `1boy`, `2girls`, `skirt`, `dress`, `long_hair`, `twintails`, `ponytail`, `cleavage`, `wide_hips`, `school_uniform`, `thighhighs`, `pants`, `short_hair`, `muscular`, … |
| 3 | **WD14 tagger v3 (secondary body scorer)** | `SmilingWolf/wd-vit-tagger-v3` → `model.onnx` + `selected_tags.csv` | **379 MB** | ~300–700 ms per 448×448 crop | 448×448 RGB (numpy/255) → 4 rating + ~9k general + ~4k character tags, sigmoid, threshold ~0.35 general | Same gender-ish tags plus **character name tags** (usable as a per-show male/female cast whitelist — see §4). Needs `onnxruntime >= 1.17`. Older `wd-v1-4-vit-tagger-v2` (373 MB) also works with same code. |
| 4 | Anime torso-parts detector (experimental silhouette features) | `deepghs/booru_yolo` → `yolov8s_aa11/model.onnx` | ~45 MB | ~120–180 ms/frame @ 640 | YOLOv8 head, 26 classes: `head, bust, shld, belly, hip, butt, …` | Detects **bust / belly-to-hip / shoulder regions** of anime characters. Could give chest/hip presence + torso aspect ratio as body-gender features. ⚠ Dataset is booru NSFW-leaning; SFW classes (`head/bust/shld/belly/hip`) usable. imgutils wrapper: `detect_with_booru_yolo(..., conf_threshold=0.25, iou_threshold=0.7)`. |
| 5 | Anime COCO-17 pose (drawn characters) | `konyshevgmbh/animated_drawings_yolov8` → `drawn_humanoid_pose.onnx` | **~7 MB** | ~100–150 ms @ 640 | YOLOv8n-pose → person box + 17 keypoints | Trained on 178k **drawn/cartoon** humanoids (AnimatedDrawings). Gives shoulder/hip keypoint pairs → shoulder-width:hip-width ratio, head:shoulder ratio. mAP50 0.956 on val. Also fine-tunable. |
| 6 | COCO pose for comparison / live-style frames | `yolo11n-pose.pt` / `.onnx` (Ultralytics) | 6 MB pt / ~17 MB onnx | **~30–50 ms @ 640 on desktop CPUs; ~100–150 ms on this laptop** (Ultralytics official: 52.4 ms CPU ONNX; i7-10700K 32 ms; Xeon 30 ms) | 640×640 → person boxes + 17 COCO keypoints | Works only on **realistic humans** — fails on stylized anime bodies (COCO-trained). Useful only in live-action path, or as torso-shape features if the show is semi-realistic. |
| 7 | Anime character-sex classifier | `deepghs/anime_ch_sex` → `caformer_s36_v1/model.onnx` (+`meta.json`) | ~100 MB (if it were available) | — | 384×384 RGB → gender labels | **Currently UNAVAILABLE** — repo returns 401/private as of Nov 2026 (the public `deepghs/anime_image_classification` Space crashes with `RepositoryNotFoundError` on it). Do **not** build on this. Kept here so nobody re-investigates it blindly. |
| 8 | Head-crop anime gender (existing primary) | `DOFOFFICIAL/animeGender-dvgg-0.8` → `dvgg_0.8_alpha_418/resnet_tiny_418.onnx` | ~45 MB (already cached) | ~15–30 ms per 224 crop | 224×224 head crop → female/male probs | Face must fill ≥80% of input (per model card). **Face-only by design** — the authors explicitly state secondary sexual characteristics are not used, and `animeGender-dvgg-0.9` is an unreleased placeholder. Keep as one vote stream. |
| 9 | Camie Tagger v2 (2025, best tagger quality — too heavy) | `Camais03/camie-tagger-v2` → `camie-tagger-v2.onnx` (+`camie-tagger-v2-metadata.json`, thresholds: macro 0.492 / micro 0.614) | **789 MB** | est. 0.5–1.5 s per 512×512 crop on this CPU (ViT, 143M params) | 512×512 RGB, **ImageNet mean/std normalization** (different from WD/ml-danbooru!), 70,527 tags | Best-in-class tagger (micro-F1 67.3% on Danbooru2024, character F1 83%) but too big/slow for nightly CPU batches. Alternative export: `deepghs/camie_tagger_onnx` (initial 214M / refined 334M params). **Skip for now; revisit if accuracy insufficient.** |
| 10 | Anime hair-color / skin-color attribute classifiers | `deepghs/anime_ch_hair_color`, `deepghs/anime_ch_skin_color` (caformer_s36 family) | ~100 MB each | ~200–400 ms @ 384 | 384×384 → attribute | Weak gender signal in anime (pink hair ≠ female). Not recommended. |

### Detection-context summary

- The repo README already states the pain point: anime **faces** are similar across genders; **bodies** differ
  (hairstyle/long hair, chest, skirts vs pants, silhouette). None of the "gender" models use bodies; the
  taggers are the only models whose training signal *includes* body/clothing evidence.
- `deepghs/anime_person_detection` is the official whole-body counterpart of the face detector already in
  `anime_models.py` — identical YOLOv8 export style, identical threshold.json convention, identical decode
  path, so it reuses `AnimeFaceDetector` code almost verbatim.

---

## 2. Danbooru tag → body-gender score (how to combine tag scores)

Danbooru tag statistics make gender heavily encoded even in "generic" tags. Recommended scoring over the
sigmoid probabilities from one tagger call on a **body crop**:

```python
FEMALE_TAGS = {   # weight: evidence strength
    "1girl": 1.00, "2girls": 1.00, "multiple_girls": 1.00,
    "skirt": 0.45, "dress": 0.45, "school_uniform": 0.25,
    "long_hair": 0.30, "twintails": 0.40, "ponytail": 0.30,
    "hair_ribbon": 0.15, "hair_ornament": 0.15, "hair_bun": 0.15,
    "cleavage": 0.40, "large_breasts": 0.40, "wide_hips": 0.40,
    "bare_shoulders": 0.25, "thighhighs": 0.25, "pantyhose": 0.20,
    "hair_between_eyes": 0.10, "blunt_bangs": 0.10, "hime_cut": 0.20,
}
MALE_TAGS = {
    "1boy": 1.00, "2boys": 1.00, "multiple_boys": 1.00, "male_focus": 0.80,
    "pants": 0.30, "shorts": 0.15, "short_hair": 0.20,
    "muscular": 0.50, "facial_hair": 0.60, "broad_shoulders": 0.40,
    "necktie": 0.10, "business_suit": 0.20, "arm_up": 0.0,
}

def body_gender_score(probs: dict[str, float]) -> float:
    """>0 → female evidence, <0 → male evidence. Calibrate thresholds on eval crops."""
    s = sum(w * probs.get(t, 0.0) for t, w in FEMALE_TAGS.items()) \
      - sum(w * probs.get(t, 0.0) for t, w in MALE_TAGS.items())
    return s
```

Vote mapping (women-protecting, fail-open — mirrors the existing policy):

- `score ≥ +0.15` (and `probs["1boy"] < 0.30`) → **Woman vote**, conf `min(1.0, 0.5 + score/2)`
- `score ≤ −0.30` (and `probs["1girl"] < 0.30`) → **Man vote** (higher bar: a wrong Man vote only causes a
  missed blur, which is the acceptable failure mode; a wrong Woman vote blurs a man, which is unacceptable —
  identical asymmetry to `--gender-threshold 0.80` in the current code)
- anything in between → `None` (uncertain), excluded from majority like today

Calibrate the two thresholds on the 17 already-ground-truthed crops in `output\anime_eval\crops\` by
extending `eval_anime.py` / `eval_danbooru.py` to also dump body-crop scores.

---

## 3. YOLO pose on CPU (feasibility) and anthropometric features

- **Speed:** Ultralytics official CPU-ONNX numbers: `yolo11n-pose` **52.4 ms @ 640**, `yolo11s-pose` 90.5 ms,
  `yolo11m-pose` 187 ms (8-thread desktop). Independent: i7-10700K ONNX 32 ms; Xeon ONNXRuntime 30 ms;
  GPU-less laptop-class CPUs land at ~100–150 ms/frame for the n-size — **acceptable** at the project's
  `--detect-every 5` fast profile.
- **Anime caveat:** COCO pose weights are trained on real humans; on flat-colored stylized bodies keypoint
  recall drops sharply. The anime-specific option is `drawn_humanoid_pose.onnx` (~7 MB, candidate #5).
- **Anthropometric features that work as *weak* body-gender evidence:** shoulder-width : hip-width ratio
  (biacromial : bi-iliocristal ~1.25 male vs ~1.15 female in reality, but anime exaggerates), torso-lean,
  head-height : shoulder-width ratio (anime females drawn with larger head:shoulder ratio). Use only as a
  tie-breaker/extra vote at low weight, never as the sole basis for a Woman vote.
- **Ultralytics person ReID / PersonTracker:** no maintained CPU-friendly ReID model ships with Ultralytics;
  the project's own nearest-center + scene-cut tracker (`match_tracks`, `postprocess_matches`) is already the
  right approach — keep it. (Heavy trackers like `boxmot`/DeepSORT with OSNet ReID would add torch + ~100 ms
  per association for marginal benefit at `detect-every 5`.)

---

## 4. Recommended architecture (fits CPU-only, ONNX, existing voting pipeline)

```
                       ┌──────────────────────────── per detection frame ───────────────────────────┐
video frame ──► AnimeFaceDetector (existing, unchanged) ──► face boxes ──► tracks (unchanged)
                                        │
                                        ├─ head_crop ──► AnimeGenderClassifier (dvgg-0.8, existing)
                                        │                   └─ FACE vote  (unchanged stream)
                                        │
                                        └─ body crop = face_to_character_box(...) widened/extended,
                                           or person_detect_v1.3_s box merged with face track
                                                │
                                                ├─ [PRIMARY]   ML-Danbooru body tagger  → body_gender_score()
                                                │              → BODY vote ("Woman"/"Man"/None, conf)
                                                │
                                                └─ [optional]  drawn_humanoid_pose torso ratios → bonus vote
                       └───────────────────────────────────────────────────────────────────────────┘

Track close (TrackAudit.finalize, style="anime"):
  * keep ALL existing men-protection bars (>=5 woman votes, mean-P bar, MAN VETO at 0.90, >=2 det frames)
  * face stream and body stream each keep their own vote counters
  * blur decision = (face stream says Woman)  OR  (body stream says Woman with its own >=5 votes & mean-score bar)
    — MAN VETO from EITHER stream still kills the track
  * both streams uncertain → skip (fail-open unchanged)
```

### Fallback order (primary → tertiary)

| Priority | Model | Role | If unavailable |
|---|---|---|---|
| PRIMARY | `deepghs/ml-danbooru-onnx` `ml_caformer_m36_dec-5-97527.onnx` (287 MB) | BODY vote from `1girl`/`1boy` + clothing/hair/chest/hip tags | fall back to SECONDARY alone (face stream as today) |
| SECONDARY | `SmilingWolf/wd-vit-tagger-v3` `model.onnx` (379 MB) | Decorrelated second opinion; character-name whitelist veto per show (`selected_tags.csv` contains character tags — a hand-made male-cast list for a given series can hard-veto or hard-confirm) | fall back to face stream only |
| TERTIARY | `DOFOFFICIAL/animeGender-dvgg-0.8` (existing, 45 MB) + optional `drawn_humanoid_pose.onnx` (7 MB) torso features | head vote (existing) + weak silhouette vote | — (already cached) |

Detector anchor (optional upgrade, independent of the gender stream): `deepghs/anime_person_detection`
`person_detect_v1.3_s/model.onnx` (44.6 MB) — replace `AnimeGenderClassifier.face_to_character_box()`
geometry guessing with a real body box: match person box ↔ face box by IoU/containment in `detect_pass()`;
blur box = person box (fixes "legs not covered" limitation listed in the README).

### CPU budget (per 2-min 24 fps clip, `fast` profile, every-5th-frame detections → 288 det frames)

| Stage | Calls | Per call | Total |
|---|---|---|---|
| face detect (existing) | 288 | ~120 ms | ~35 s |
| dvgg head vote (existing) | 288 | ~20 ms | ~6 s |
| ML-Danbooru body tag **every 2nd detection** (`--anime-tag-every 2`) | ~144 | ~300 ms | ~43 s |
| person detector (optional box upgrade) | 288 | ~140 ms | ~40 s |

Even with everything on, the anime pass-1 stays in the same few-minutes ballpark as the live `fast`
profile (5 min) — the tagger is the most expensive item, hence tag every 2nd–3rd detection (a track still
amasses ≥5 votes within any shot longer than ~4 s), and skip tagging tracks already vetoed/decided.

### RAM

Peak concurrent: face/person detector (~0.5 GB) + tagger (~1–2 GB) + ffmpeg/QSV later in pass 2 →
comfortably inside 16 GB **if tagger and detector run sequentially per frame** (they do in the existing
single-threaded `detect_pass()` loop).

### Download sizes (one-time, to `models\anime\`)

| File | Size |
|---|---|
| `person_detect_v1.3_s/model.onnx` (+ `threshold.json`) | 44.6 MB |
| `ml_caformer_m36_dec-5-97527.onnx` + `tags.csv` | 287 MB + ~1 MB |
| `wd-vit-tagger-v3/model.onnx` + `selected_tags.csv` | 379 MB + 254 kB |
| `drawn_humanoid_pose.onnx` (optional) | ~7 MB |
| `yolov8s_aa11/model.onnx` (experimental) | ~45 MB |
| **Total recommended set** | **≈ 720 MB** |

---

## 5. Integration notes (concrete, referencing current code)

1. **`anime_models.py`** — add alongside the existing classes, reusing the established patterns:
   - New URL constants next to `HF_FACE` / `HF_GENDER`, e.g.
     `HF_PERSON  = ".../deepghs/anime_person_detection/resolve/main/person_detect_v1.3_s/{name}"`
     `HF_TAGS    = ".../deepghs/ml-danbooru-onnx/resolve/main/ml_caformer_m36_dec-5-97527.onnx"`
     `HF_TAGS_CSV= ".../deepghs/ml-danbooru-onnx/resolve/main/tags.csv"`
   - Extend `ensure_models()` with the two extra downloads (same `urllib.request.urlretrieve` +
     `subprocess.run([sys.executable, "-c", ...])` pattern already used; target files under `ANIME_DIR`).
   - New class `AnimePersonDetector` — **copy of `AnimeFaceDetector`** (same `_letterbox`, same `(5,N)`
     decode + NMS) with `default_thr = 0.324` (repo-documented threshold for v1.3_s).
   - New class `AnimeBodyGender` mirroring the `AnimeGenderClassifier` interface:
     `classify(crop_bgr) -> ("Woman"|"Man"|None, conf)`; internally loads `tags.csv` once (12,547 rows,
     same CSV parsing as `eval_danbooru.py`), precomputes the FEMALE/MALE tag index lists, preprocesses
     448×448 RGB/255 (same `prep()` as `eval_danbooru.py`), sigmoid, computes `body_gender_score`,
     maps to votes with the §2 thresholds. Keep the fail-open try/except + `self.errors` counter contract.
   - Add a static `AnimeBodyGender.body_crop(frame, face_box, W, H, ...)` — a taller variant of
     `face_to_character_box()` (e.g. `height_scale≈6–8` face-heights ≈ full body when the character is
     standing); clamp to frame; optionally intersect with `AnimePersonDetector` boxes.
2. **`video_blur.py`**:
   - `detect_pass()`: in the `args.style == "anime"` branch, also construct
     `body = AnimeBodyGender(...)` (lazy; construct only when `--anime-body-gender on`).
   - Where votes are recorded (`audits[uid].add_vote(*classifier.classify(vote_crop), idx)`), add
     `audits[uid].add_body_vote(*body.classify(body_crop), idx)` gated by
     `idx // args.detect_every % args.anime_tag_every == 0` to enforce the every-Nth budget.
   - `TrackAudit`: add `body_votes: Counter`, `body_confs_woman`, `body_confs_man`, `body_scores`;
     extend `add_vote()` or add `add_body_vote()`; extend the `style == "anime"` branch of
     `finalize()` with the fusion rule from §4 (MAN VETO now checks **both** streams' peak Man scores).
   - `extract_face_or_person()`: for anime, return **both** crops (or add a sibling
     `extract_anime_crops()` returning `(head_crop, body_crop)`), reusing `head_crop()` and the new
     `body_crop()`.
   - New CLI flags: `--anime-body-gender {on,off}` (default on after validation), `--anime-tag-every N`
     (default 2), `--anime-body-twoman` (default 0.15), `--anime-body-tman` (default 0.30).
   - Audit JSON: extend the `anime_policy` dict and per-track records with body-stream counters so every
     blur stays explainable (project requirement).
   - Optional blur-box upgrade: swap `face_to_character_box()` for `AnimePersonDetector` boxes when a
     person box overlaps the face track (better full-body blur coverage; the README lists
     "legs not covered" as a known limitation).
3. **`eval_anime.py` / `eval_danbooru.py`** — before touching `video_blur.py`, extend the crop-dump eval to
   run the body tagger on **body crops** of the 17 ground-truthed crops and print
   `1girl / 1boy / skirt / dress / long_hair / cleavage / ...` scores + computed `body_gender_score`;
   pick thresholds from that table (this is the direct redo of the earlier contradictory-tags experiment,
   with the crop-geometry hypothesis fixed).
4. **Audio side (dialogue timing + voice gender cross-check)** — see §6; hooks in `audio_clean.py`
   (it already extracts and denoises the track) can emit `female_speech` time windows; matching those
   against blur segments is a reporting feature, not a gate.

---

## 5b. Voice / audio cross-check (pip-installable, CPU-feasible)

| Tool | Pip | Size / dep | CPU speed | Use here |
|---|---|---|---|---|
| **Silero VAD** | `pip install "silero-vad[onnx-cpu]"` (v6.3; pulls `onnxruntime>=1.16.1`, numpy) | 1.3 MB ONNX | <1 ms per 32 ms chunk (≫50× realtime, 1 thread) | Dialogue-vs-music segmentation to time-stamp speech regions (complements DeepFilterNet3 already in `audio_clean.py`). |
| **faster-whisper** | `pip install faster-whisper==1.2.0` (CTranslate2 backend, int8) | small: ~500 MB, RAM ~1 GB | RTF ≈ 0.10–0.30 on 8-thread desktop; ≈0.3–0.6 on laptop iGPUs → 2 h movie ≈ 40–70 min | Timed dialogue transcript; with `word_timestamps=True` you get per-line timings to align speech to visible tracks. |
| **inaSpeechSegmenter** | `pip install tensorflow-cpu` + `pip install inaSpeechSegmenter==0.8.0` | TF install ~500 MB; models few MB | near-realtime segmentation | **Speaker gender from audio** (`Segmenter(detect_gender=True)` → `male`/`female` segments). ⚠ Trained on French speakers; voices in anime dubs/subs are exaggerated — treat as weak signal. Singing is labeled `music`, which conveniently excludes OP/ED/insert songs. |
| Pitch heuristic (cheap alternative) | `pip install pyworld==0.3.4` | ~1 MB, no TF | ≫50× realtime | Median F0 > ~165 Hz over a speech segment → female-leaning voice. Crude but zero-dependency cross-check. |
| OpenVoice | (not recommended) | — | — | Voice **cloning**/tone-color transfer, not gender classification — wrong tool for this pipeline. |

**Caveat that matters:** voice gender does not automatically map to an on-screen *track* (needs speaker
diarization, which is heavy — pyannote pulls torch + HF auth). Practical use: report-level cross-check
("this blur segment overlaps female speech") rather than a voting gate; keep it out of the fail-open
policy initially.

---

## 6. Risks & mitigations

1. **Danbooru taggers were trained on single-character illustrations**, not video frames (motion blur,
   letterboxing, interlacing, background characters). *Mitigate:* crop body region, upscale small crops to
   ≥448 with LANCZOS, ≥5 votes per track (existing bar), per-show threshold calibration via the eval
   crops; the earlier contradictory-tags result happened on **head** crops — re-validate on body crops.
2. **Wrong Woman vote on a man is the catastrophic failure** (bishounen problem the project already fights).
   *Mitigate:* keep the whole existing men-protection stack (≥5 votes, mean-P bar, MAN VETO 0.90, ≥2 det
   frames) and apply it to the body stream too; require `1boy` to be low for a Woman vote; body-stream Man
   votes also veto.
3. **Multi-character crops:** a tall body crop can swallow a second character's torso → contaminated votes.
   *Mitigate:* cap crop width (`width_scale` like today's 1.9); skip the body vote when another face box
   lies inside the body crop (all faces are already detected — cheap check in `detect_pass()`).
4. **`deepghs/anime_ch_sex` is dead/private (401)** and the maintainer publicly says no reliable anime
   gender model exists (imgutils #163) → the tag-score approach is genuinely the best open option; set
   accuracy expectations accordingly (this is a recall improvement, not a solved problem).
5. **CPU throughput:** the tagger is 3–5× the face detector per call. *Mitigate:* `--anime-tag-every 2`,
   skip decided/vetoed tracks, 4 intra-op threads (project already does `//2` for the gender model).
6. **onnxruntime compatibility:** WD v3 needs `onnxruntime >= 1.17`; the ml-danbooru export is older and
   tolerant. Pin `onnxruntime>=1.17,<1.20` unless the rest of the stack is verified on newer.
7. **RAM:** ml_caformer peaks ~1–2 GB during inference (DeepWiki benchmark ≈2 GiB with the imgutils
   wrapper; raw ONNX Runtime is lower). Sequential per-frame execution keeps 16 GB safe alongside QSV.
8. **Chibi / SD / extremely stylized shows:** body tag evidence collapses → votes become uncertain →
   fail-open skip (acceptable per policy; same behavior as today's uncertain face votes).
9. **booru_yolo is NSFW-dataset-derived:** only its SFW torso classes (`head,bust,shld,belly,hip`) should
   ever be consumed; it's listed for completeness, not part of the recommended default path.
10. **Camie v2 (789 MB)** is the quality ceiling but too slow for nightly CPU batches; keep it as a
    future "if accuracy is insufficient" upgrade, possibly at 384 px.

---

## 7. Concrete next steps (order)

1. Extend `eval_danbooru.py` to tag **body crops** (built with a temporary `body_crop()`) of the 17
   ground-truthed crops; print full tag list + computed score; pick `--anime-body-twoman/-tman`.
2. Add `AnimePersonDetector` + `AnimeBodyGender` to `anime_models.py` (download + classes).
3. Wire the body vote into `TrackAudit` + `finalize()` + CLI flags in `video_blur.py`; rerun the HAIKUWI
   2-min slice; compare audit JSON blurred/skipped counts and inspect the newly-blurred tracks.
4. Optional: person-detector blur boxes (full-body coverage) behind `--anime-body-boxes on`.
5. Optional audio stage: silero-vad + faster-whisper timings in `audio_clean.py`; report-level
   voice-gender cross-check via inaSpeechSegmenter or pyworld F0.
