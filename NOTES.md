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

### Change built: tiled views

Every sampled frame is now encoded as seven views: the letterboxed full frame (view 0,
exactly as before) and six overlapping 720 x 720 tiles in 2 rows x 3 columns (views 1 to
6, row by row from the top left). Neighbouring tiles overlap by 120 px horizontally and
360 px vertically, so any object up to 120 px across lies wholly inside at least one tile
(tested). All views are stored (`embeddings.npy` is 480 x 7 x 512) and pooled at search
time: `full` uses view 0 only, `max` the best view, `mix` the mean of the full-frame score
and the best tile score. Because every view is kept, the same index ranks the same frames
with and without tiles: `full` pooling on the tiled index reproduced the baseline exactly
(identical rank and margin for all 13 queries), which checks that adding tiles did not
change the full-frame vectors.

### Q06 labels tightened during the analysis

The first tiled run put Q06's top frame at V1 5.5 s. Looking at that frame showed the
backpack hidden behind a passer-by, so the "whole of V1" label was too generous. The
backpack area was checked every 0.5 s (`docs/stage2_q06_visibility.jpg`) and Q06 now
only counts frames where it is visible (hidden at about 0.5-1.0, 5.0-6.5, 10.5-15.5, 48.5
and 56.5-58.5 s). Every setting below was scored with the same tightened labels; the
baseline's numbers do not change because its best V1 frame (2.0 s) is a visible one.

### Results

| Setting | hit@1 | hit@5 | MRR | Mean margin | Min margin |
|---|---|---|---|---|---|
| Baseline (no tiles) | 7/13 | 8/13 | 0.581 | 0.0128 | -0.0340 |
| Tiles, `full` pooling | 7/13 | 8/13 | 0.581 | 0.0128 | -0.0340 |
| Tiles, `max` pooling | 7/13 | 8/13 | 0.592 | 0.0131 | -0.0508 |
| **Tiles, `mix` pooling (default)** | 7/13 | **9/13** | **0.616** | **0.0155** | -0.0345 |

Rank of the best correct frame (margin) per query:

| Query | Baseline | Tiles `max` | Tiles `mix` |
|---|---|---|---|
| Q01 waiting area | 235 (-0.0191) | 8 (-0.0051) | 80 (-0.0117) |
| Q02 bus | 1 (+0.0533) | 1 (+0.0498) | 1 (+0.0450) |
| Q03 cyclist | 1 (+0.0093) | 1 (+0.0354) | 1 (+0.0206) |
| Q04 pink bench | 67 (-0.0084) | **1 (+0.0016)** | 2 (-0.0012) |
| Q05 pedestrian after | 1 (+0.0055) | 1 (+0.0055) | 1 (+0.0103) |
| Q06 camouflage backpack | 4 (-0.0071) | 2 (-0.0040) | **1 (+0.0003)** |
| Q07 hydrant | 1 (+0.1010) | 1 (+0.1017) | 1 (+0.1079) |
| Q08 dispensers | 1 (+0.0182) | 1 (+0.0273) | 1 (+0.0230) |
| Q09 snack packets | 1 (+0.0565) | 1 (+0.0443) | 1 (+0.0547) |
| Q10 red top left of chairs | 9 (-0.0083) | 48 (-0.0123) | 20 (-0.0068) |
| Q11 bending over a bag | 140 (-0.0340) | 137 (-0.0508) | 138 (-0.0345) |
| Q12 reaching for drinks | 1 (+0.0051) | **48 (-0.0105)** | **10 (-0.0036)** |
| Q13 getting up | 6 (-0.0052) | 51 (-0.0124) | 3 (-0.0024) |

### Same ranked evidence before and after: Q06

Top five frames for Q06 on the same 480 frames (`experiments/stage2_tiles/q06_evidence.jpg`
draws them; "hidden" means the backpack is behind a person at that moment):

| Rank | Baseline (full frame) | Tiles, `mix` (default) | Tiles, `max` |
|---|---|---|---|
| 1 | V4 48.0, wrong clip | **V1 2.0, visible** (tile 5) | V1 5.5, hidden (tile 5) |
| 2 | V4 47.5, wrong clip | V1 1.0, hidden (tile 5) | V1 50.0, visible (tile 5) |
| 3 | V4 52.5, wrong clip | V1 50.0, visible (tile 5) | V1 50.5, visible (tile 5) |
| 4 | V1 2.0, visible | V1 5.5, hidden (tile 5) | V1 53.0, visible (tile 5) |
| 5 | V4 37.5, wrong clip | V1 56.0, visible (tile 5) | V1 1.0, hidden (tile 5) |

Tiles move every top frame into the right clip, but all of them win through tile 5, the
bottom-middle tile, which shows a large empty black bench and not the backpack (the
backpack is in tile 3; `docs/stage2_q06_views.jpg`). Three Q06 probes on the same index
(`experiments/stage2_tiles/q06_probe_*`) show what drove the match:

| Probe | Full frame only | Tiles, `max` |
|---|---|---|
| full Q06 text | V4 48.0 | V1 5.5 via tile 5 (backpack hidden) |
| "a camouflage-pattern backpack" | V2 52.0 (parking lot) | V2 58.5 via tile 4 (parking lot) |
| "a black bench" | V3 55.5 (gym bleachers) | V1 6.5 via tile 5 |

With tiles, "black bench" alone retrieves the same V1 frames through the same tile, while
the backpack on its own is still not found anywhere. The tiles fixed the clip by making
the bench large, not by making the backpack recognisable.

### Prediction check

1. *Q06 moves to a V1 frame at rank 1 with a positive margin.* Only in form. With `mix`
   it is rank 1, but by +0.0003, and two of its top five frames have the backpack hidden;
   with `max` it is rank 2. The mechanism predicted (the backpack becoming recognisable at
   22 x 34 px) was not confirmed: the probes show the bench, not the backpack, decided it.
2. *Q01 and Q04 stay wrong and may get worse.* Wrong. Both improved: Q04 became correct
   with `max` (tile 1 shows the person on the pink bench large) and Q01 rose from rank 235
   to 8. The prediction assumed tiles only help small objects; they also help any query
   whose evidence is one region of the frame.
3. *Cost about 7x for encoding, about 7 MB index, query latency about the same.* Right for
   encoding (6.2x) and the index (6.8 MB); query latency rose more than expected, by 7 ms
   at the median (16%) and 17 ms at p95, because scoring 3,360 views per query is not free
   on this CPU.

The general lesson: a tile makes whatever fills it dominant. When a query names a small
target and a large context ("backpack on a black bench", "reaching toward the drinks on
the table next to the bleachers"), the context fills a tile and outscores the target.
That is also why Q12 regressed: tile 4 of V3 is mostly the drinks table and bleachers, so
frames without anyone reaching (35.0, 34.5, 50.0 s) win.

### Regressions and cost

On the earlier queries (Q01 to Q05) nothing that was correct became wrong under the
default `mix`: Q01 and Q04 improved in rank, Q03 and Q05 gained margin, Q02's margin fell
from 0.053 to 0.045. Among the new queries, Q12 was lost (rank 1 to 10) and Q10 fell
(rank 9 to 20).

| | Baseline | Tiles (2x3) | Ratio |
|---|---|---|---|
| Views encoded | 480 | 3,360 | 7x |
| CLIP encoding time | 26.7 s | 165.5 s | 6.2x |
| Decoding and preprocessing | 11.1 s | 10.6 s | about the same |
| Total indexing (4 one-minute clips) | 37.8 s | 176.1 s | 4.7x |
| Index on disk | 986.5 KB | 6,746.5 KB | 6.8x |
| Embeddings held in memory at search | about 1.0 MB | about 6.9 MB | 7x |
| Images per CLIP forward pass at indexing | 16 | 112 (input tensor about 67 MB, calculated) | 7x |
| Warm query latency, p50 / p95 | 43.9 / 48.8 ms | 50.9 / 65.5 ms | 1.16x / 1.34x |
| Batched queries, per query | 32.8 ms (Checkpoint 1, 5 queries) | 36.6 ms (13 queries) | |

### Decision

(Superseded by `focus` pooling, see the follow-up below.) Tiles with `mix` pooling were
made the default at the checkpoint 2 commit: top-1 accuracy is unchanged (7/13), but the
correct evidence is ranked higher overall (MRR 0.581 to 0.616, hit@5 8 to 9), four of the
six baseline misses move closer to the top (Q01, Q04, Q06, Q13), and no earlier query was
lost. The price is 4.7x indexing time and one regression (Q12). `max` gives the largest
gains on region-level queries but the worst regressions on action queries, so it was not
chosen. `--tiles none` and `--pooling full` restore the baseline. With 13 queries this is
weak evidence; it is a direction, not a proven improvement.

### Test for the investigated failure

`tests/test_pipeline.py::test_small_object_is_found_through_a_tile_but_not_the_full_frame`
reproduces the Q06 failure in miniature with a stand-in encoder that only "sees" a red
object when it covers more than 0.4% of a view: a 10 px object in a 320 x 180 frame is
missed by the full view and ranked first through a tile. It checks the tiling and pooling
logic, not CLIP itself; the probes above show that on the real model the backpack is still
not recognised. `test_tiles_cover_the_frame_and_contain_small_objects` checks that the
tiles cover every pixel and that any object up to the overlap size fits wholly in a tile.

### What would address the remaining misses

- A model that sees finer detail (ViT-B/16 or a higher-resolution CLIP) for small targets.
- Splitting a query into its target and its context ("backpack" and "black bench") and
  requiring both, so a large context cannot outscore a missing target (tried below as
  `focus` pooling).
- Re-checking the top few frames with a stronger vision-language model for actions
  (Q11 to Q13), where a single still frame is a weak signal.

### Follow-up after the checkpoint 2 commit: focus pooling

The probes showed tiles being won by the query's context ("a black bench", "the table
next to the gym bleachers") rather than its target. `focus` pooling keeps the whole query
for the full frame but scores the tiles against the target phrase only: the words before
the first context marker such as "on", "near", "between" or "behind"
(`retrieval/search.py: target_phrase`). "Find a camouflage-pattern backpack resting on a
black bench." becomes "a camouflage-pattern backpack resting" for the tiles. It needs no
re-indexing; each query's whole text and target phrase are encoded together in one
batch. A similar idea, scoring local crops mainly
against a short subject phrase, appears in another candidate's public repository for this
exercise (github.com/usaidm291/-semantic-video-retrieval, checkpoint 2), which we read
after our checkpoint 2 commit; the target/context split was already listed above as our
next step, this implementation is our own, and no code was copied.

The rule for adopting it was set before running it: become the default only if hit@1 or
MRR improves over `mix` and none of Q01 to Q05 is lost.

| Setting | hit@1 | hit@5 | MRR | Mean margin | Min margin |
|---|---|---|---|---|---|
| Tiles, `full` (baseline) | 7/13 | 8/13 | 0.581 | 0.0128 | -0.0340 |
| Tiles, `mix` | 7/13 | 9/13 | 0.616 | 0.0155 | -0.0345 |
| **Tiles, `focus` (new default)** | **8/13** | 8/13 | **0.625** | 0.0101 | -0.0351 |

| Query | `mix` | `focus` | What changed |
|---|---|---|---|
| Q04 person on a pink bench | 2 (-0.0012) | **1 (+0.0056)** | tiles look for the seated person; the full frame still carries "pink bench near a window" |
| Q06 camouflage backpack | 1 (+0.0003) | 1 (+0.0034) | the bench no longer decides; margin ten times larger, top frame V1 50.0 s with the backpack visible |
| Q12 reaching for drinks | 10 (-0.0036) | **1 (+0.0030)** | the person reaching outweighs the table |
| Q08 silver dispensers | **1 (+0.0230)** | 32 (-0.0152) | without "near the gym bleachers", V4's lockers and the drinks on its snack table win (tile 6) |
| Q13 getting up | 3 (-0.0024) | 158 (-0.0172) | without "behind the snack table", people rising from V1's benches win |
| Q10 red top left of chairs | 20 | 14 | slightly better |

`focus` fails in the mirror image of `mix`: when the context is a large object (a bench,
a table) dropping it helps, and when the context is what identifies the place (the gym,
the snack table) dropping it hurts. It met the rule (8/13 against 7/13, MRR 0.625 against
0.616, Q01 to Q05 all kept) and is the default; `--pooling mix` keeps the checkpoint 2
behaviour.

Cost: encoding a second phrase per query raises warm latency. Encoded in two separate
passes it was p50 91.0 ms / p95 108.9 ms; encoding both phrases in one batch brought it to
p50 69.4 ms / p95 102.6 ms with identical answers (`mix`: 50.9 / 65.5 ms; baseline:
43.9 / 48.8 ms). Indexing cost is unchanged. A version that keeps the place words but drops only large objects would need
an understanding of which context matters, which a simple phrase split does not have.

