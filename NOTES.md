# Notes

## Checkpoint 1: find the moment

### Sampling strategy

Uniform sampling in time at **2 frames per second**: every frame is decoded in order
and the first frame of each 0.5 s slot is kept, giving 120 frames per 60 s clip.

Why this choice:

- Both clips come from fixed cameras with no cuts, so shot or scene-change detection
  would return almost nothing useful.
- The events asked about stay on screen for several seconds (the bus crossing,
  the cyclist, the pedestrian), so a sample every 0.5 s puts many frames inside
  every event, including slow actions such as someone sitting on a bench that
  motion-based keyframes could skip.
- Cost stays small: 240 frames in total, indexed in about 18 s on a laptop CPU.
  Every frame (30 fps) would cost 15 times more for near-duplicate frames;
  1 fps would halve the cost with coarser timestamps.

Timestamps come from the decoder clock: each frame's presentation timestamp,
measured from the start of the stream (OpenCV's FFmpeg backend). `frame_index / fps`
is kept as a cross-check, and the manifest records the largest difference between the
two clocks for every video. On V1 and V2 the two clocks agree exactly (difference 0.0 s
over all 1,800 frames of each clip), and our frames at 16.0 s, 36.0 s and 52.5 s of V2
were pixel-identical to frames decoded by ffmpeg at those times (mean absolute
difference 0.00). On a generated variable-frame-rate clip (10 fps, then 5 fps)
`frame_index / fps` is wrong by up to 1.35 s while the decoder clock matches ffprobe;
this is now a test. The contact sheet finds each answer frame on the same clock.

### Preprocessing

CLIP's default preprocessing resizes the short side to 224 px and centre-crops,
which throws away the left and right 22% of a 16:9 frame. Frames are therefore
**letterboxed**: scaled to fit inside 224 x 224 and padded with CLIP's mean colour,
which becomes exactly zero after normalisation. `docs/what_clip_sees.png` shows the
result. The Q03 answer (V2 30.5 s) has the cyclist in the leftmost part of the frame,
inside the area a centre crop would remove. Measuring Q03 with centre cropping is a
planned ablation, not yet run.

### Run record (current index and search)

| Item | Value |
|---|---|
| Model | open_clip `ViT-B-32-quickgelu`, weights tag `openai` |
| Weights | Hugging Face `timm/vit_base_patch32_clip_224.openai`, revision `a6f597a30f7b82c51704746581f9a4e41421e878`, `open_clip_model.safetensors`, 605,143,284 bytes, SHA-256 `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31` |
| Libraries | open_clip 4.3.0, torch 2.16.0+cpu, opencv-python-headless 5.1.0.95 |
| Device | CPU (HP Pavilion laptop, AMD Ryzen 5, 16 GB RAM, no CUDA GPU) |
| Videos | V1, V2: 60 s each, 1920x1080, 30 fps |
| Frames processed | 240 (120 per video, 2 fps) |
| Embeddings | 240 x 512, float32 |
| Index size | 505,138 bytes (`embeddings.npy` 491,648 + `frames.json` 13,490) |
| Indexing time | 19.0 s (CLIP encoding 13.4 s, decoding and letterboxing 5.6 s), plus 2.2 s model load |
| Warm query latency | p50 49.9 ms, p95 52.3 ms (mean 49.1, max 54.9) over 25 single-query runs; 32.8 ms per query when the 5 queries run as one batch |

The weights identifiers are written into `index/manifest.json` at indexing time, and
the search command compares the loaded weights' revision with it
(`weights_check: match` in `search_details.json`). Warm latency is measured after one
warm-up query: prompt, tokenisation, text encoding, similarity against all 240 frames
and ranking; model loading (about 2 s) is excluded. CLIP is about 70% of indexing time,
so image encoding is the part to optimise. Timings vary by a few seconds between runs
on the same laptop (17.6 s to 22.3 s for identical index runs).

### Results

All answers were checked by eye against the frame cut from the MP4 (contact sheet).

| Query | Answer | Score | Visible at that frame |
|---|---|---|---|
| Q01 waiting area with rows of benches | V1 14.5 s | 0.2615 | yes |
| Q02 large white bus in the foreground | V2 19.0 s | 0.3663 | yes |
| Q03 someone riding a bicycle between parked cars | V2 30.5 s | 0.3059 | yes |
| Q04 person seated on a pink or red bench near a window | V1 23.5 s | 0.1747 | yes |
| Q05 pedestrian walking left after the bus and bicycle are gone | V2 49.0 s | 0.2720 | yes |

### Experiments

**1. Model activation fix (QuickGELU).** The first runs used the open_clip name
`ViT-B-32` with `openai` weights. The full console log warned that the OpenAI weights
were trained with QuickGELU while that model config uses standard GELU, so every
embedding was computed by a slightly different network than the one trained.
Switching to `ViT-B-32-quickgelu` removed the warning. Outputs of the buggy runs are
kept in `experiments/stage1_gelu_bug/`.

**2. Prompt mode.** CLIP was trained on image captions, not commands, so `caption`
mode removes a leading "Find"/"Show" and prefixes "a photo of".

| Setting | Q01 | Q02 | Q03 | Q04 | Q05 | Correct |
|---|---|---|---|---|---|---|
| GELU bug, raw | V1 14.5 | V2 17.5 | V2 30.5 | V1 20.0 | V2 49.0 | 5/5 |
| GELU bug, caption | V1 14.5 | V2 17.5 | V2 30.5 | V1 11.0 | V2 49.0 | 5/5 |
| QuickGELU, raw | V1 14.5 | V2 19.0 | V2 30.5 | V1 25.5 | **V2 17.5 (bus)** | 4/5 |
| QuickGELU, caption (default) | V1 14.5 | V2 19.0 | V2 30.5 | V1 23.5 | V2 49.0 | 5/5 |

The buggy model scored 5/5 and the corrected one 4/5 with raw prompts: with five
queries a lucky answer can hide a real bug, so the known bug was fixed regardless.
Caption mode became the default because it is better motivated and was the only
corrected setting with 5/5; five queries is weak evidence, so both modes stay available.

**3. Resize mode, measured against labelled windows.** `eval/ground_truth.json` holds
hand-labelled time windows where each query's evidence is visible (drafted from frame
strips at exact timestamps, then checked against the videos). `retrieval/evaluate.py`
ranks every frame and reports hit@1, hit@5, MRR and the margin: best correct score minus
best wrong score, so a positive margin means a correct answer and its size shows how
safe it is. Main.py never reads the labels. Three indexes were built from the same frames
(`experiments/ablation_stage1.json`):

| Resize | Prompt | hit@1 | MRR | Mean margin | Min margin |
|---|---|---|---|---|---|
| letterbox | raw | 4/5 | 0.900 | 0.0220 | -0.0015 |
| **letterbox** | **caption** | **5/5** | **1.000** | 0.0226 | **+0.0055** |
| squash | raw | 4/5 | 0.808 | 0.0275 | -0.0280 |
| squash | caption | 4/5 | 0.811 | 0.0314 | -0.0267 |
| crop | raw | 4/5 | 0.817 | 0.0357 | -0.0127 |
| crop | caption | 4/5 | 0.829 | 0.0374 | -0.0126 |

Per-query margins (caption prompts):

| | Q01 | Q02 | Q03 | Q04 | Q05 |
|---|---|---|---|---|---|
| letterbox | +0.0377 | +0.0533 | +0.0093 | +0.0073 | +0.0055 |
| squash | +0.0776 | +0.0625 | +0.0148 | +0.0288 | rank 18 (-0.0267) |
| crop | +0.0999 | +0.0547 | +0.0218 | +0.0234 | rank 7 (-0.0126) |

Letterbox with caption prompts is the only setting that answers all five and stays the
default. Squash and crop both fail Q05 by ranking bus frames (19.0 to 19.5 s) first,
the same bag-of-words failure analysed below. They do, however, give larger margins on
Q01 to Q04: both show the content bigger (squash stretches it vertically, crop magnifies
it by 1.8x but discards the edges), and the cyclist in Q03 gains most from it. This is
evidence that magnified views help small objects, which is the starting point for
Checkpoint 2: keep the full letterboxed frame for context and add magnified views. Five
queries are weak evidence, so these are directions, not conclusions.

### Weak result: Q05 and the words "after the bus and bicycle are gone"

With raw prompts, Q05 ("Show a pedestrian walking left across the foreground after the
bus and bicycle are gone.") returned **V2 17.5 s, a frame where the bus is in the
foreground**, the opposite of the request.

**Explanation.** CLIP compresses a sentence into one vector that behaves much like a
bag of concepts. It has no notion of "after" or "gone", so naming the bus and the
bicycle pulls the query vector towards frames that contain them.

**Test.** If this is right, the clause alone should rank bus frames first, and
removing the clause should rank pedestrian frames first. Raw mode, same index
(`experiments/q05_probe_*`):

| Query variant | Top-5 frames (V2) | Contents |
|---|---|---|
| full query | 17.5, 50.5, 49.0, 58.0, 16.5 | bus frame wins |
| without the clause | 49.0, 52.0, 50.5, 51.0, 57.5 | all pedestrian frames |
| clause only ("the scene after the bus and bicycle are gone") | 17.0, 15.5, 17.5, 16.5, 15.0 | all bus frames |

The prediction held: the clause on its own retrieves exactly the frames it asks to
exclude. Caption mode answers Q05 correctly, but a bus frame (15.5 s) still ranks
4th (0.2665 against the winner's 0.2720), so that success is fragile. A robust fix
needs the query split into events and their order checked over time (Checkpoint 4).

### Other observations

- Q03 is close: after the correct cyclist frame (0.3059), the next three are
  pedestrian frames (0.2967 and below). CLIP reacts to "someone" more than to the
  bicycle, which is about 60 px wide in a 1920 px frame and only about 7 px after
  resizing to 224 px.
- Q04 scores lowest (0.1747). The pink bench and the person are small, and almost
  every V1 frame matches, so any V1 frame with someone on the bench is acceptable.
- Every query returns `FOUND`: the baseline cannot yet say "no match".

## Checkpoint 2: search for details

Two clips were added (V3, a school gym; V4, a locker corridor with a snack table) and
eight queries about small objects, clothing and actions (Q06 to Q13). All 13 queries are
answered over all four videos. Time windows for Q06 to Q13 were added to
`eval/ground_truth.json`.

### Frozen baseline

The Checkpoint 1 code was run unchanged (git tag `stage2-frozen-baseline`) on the four
videos: 480 frames, index 986.5 KB, indexed in 37.8 s (CLIP 26.7 s, decoding 11.1 s) plus
2.6 s model load; warm query p50 43.9 ms, p95 48.8 ms. Results are in
`experiments/stage2_baseline/` (answers, top-5 details, evaluation, contact sheet).

| Query | Baseline answer | Inside a labelled window | What the frame shows |
|---|---|---|---|
| Q01 waiting area with rows of benches | V3 34.5 | no | the gym; its bleachers read as rows of benches |
| Q02 white bus | V2 19.0 | yes | |
| Q03 cyclist | V2 30.5 | yes | |
| Q04 person on a pink or red bench | V3 56.5 | no | the gym's red bleachers |
| Q05 pedestrian after the bus and bicycle | V2 49.0 | yes | |
| Q06 camouflage backpack on a black bench | V4 48.0 | no | the corridor; the right clip (V1) only ranks 4th |
| Q07 red fire hydrant | V2 53.5 | yes | |
| Q08 silver drink dispensers | V3 44.0 | yes | |
| Q09 orange snack packets | V4 48.0 | yes | |
| Q10 red top left of all chairs | V3 54.5 | no | right clip, wrong time: nobody in red left of the chairs |
| Q11 black jacket, green shoes, bending over a bag | V3 50.0 | no | wrong clip |
| Q12 light blue, reaching toward the drinks | V3 54.5 | yes | |
| Q13 blue shirt getting up behind the snack table | V4 1.5 | no | right place, but the person is still seated |

7 of 13 are correct. Q01 and Q04 were correct with two clips and fail now: adding the gym
introduced red bleachers that match "rows of benches" and "red bench" better than the
waiting room does. That regression comes from the collection, not from a code change.

### One miss inspected: Q06

Q06 asks for "a camouflage-pattern backpack resting on a black bench". In V1 the backpack
sits on a black bench for the whole clip, yet the baseline answers with V4 (0.1905) and
the best V1 frame (2.0 s, 0.1835) ranks 4th, a margin of -0.007.

In the original 1920x1080 frame the backpack is about 70 x 110 px. Letterboxing the
frame to 224 px scales it by 0.117, leaving about 8 x 13 px: a quarter of one 32 x 32
patch, the unit ViT-B/32 works on. The camouflage pattern is gone and the backpack is a
khaki blob (`docs/stage2_q06_inspection.jpg`: original, what CLIP receives now, and the
same area from a 720 px tile).

**Prediction, written before any code change.** Change: besides the letterboxed full
frame, encode six overlapping 720 x 720 tiles of every frame (2 rows x 3 columns) and score
a frame by its best view. The backpack then covers about 22 x 34 px.

1. Q06 moves to a V1 frame at rank 1 and its margin turns positive.
2. Q01 and Q04 stay wrong and may get worse: they fail because of the gym bleachers, not
   because anything is small, and tiles of the bleachers will match "benches" even better.
3. Cost: CLIP encoding grows about 7x (27 s to roughly 190 s on this laptop) and the index
   from about 1 MB to about 7 MB. Query latency stays about the same, because encoding the
   query text dominates and scoring 3,360 vectors instead of 480 is a small matrix product.
