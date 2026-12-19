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


## Checkpoint 3: say NOT_FOUND when the evidence is missing

Seven queries were added (Q14 to Q20), for 20 in total over V1 to V4. Four describe things
that are not in any clip. The system must now answer `{"id": ..., "status": "NOT_FOUND"}`
when nothing matches, without rejecting real matches.

### Labels for Q14 to Q20

Drafted with the AI assistant from frame strips and added to `eval/ground_truth.json`
(`checked_by_author: false` until the author confirms them):

| Query | Label | How it was checked |
|---|---|---|
| Q14 cyclist on the gym floor | absent | V3 every 2 s: people walk on the floor, no bicycle |
| Q15 small sign on a slim black pole, waiting room | V1 0 to 60 s | zoomed crop of V1's left wall every 3 s |
| Q16 bright yellow school bus | absent | the only bus (V2) is white; all clips every 2 s |
| Q17 light handbag on a black bench beside a seated person in a light top | V1 0 to 60 s | zoomed crop every 3 s |
| Q18 person in a yellow motorcycle helmet, locker hallway | absent | V4 every 1 s around the table, every 2 s overall |
| Q19 exchange across the snack table, customer in dark sunglasses | V4 50.5 to 52.0 s | every 0.27 s: hands meet across the table at about 51.5 s. At 1.3 to 1.9 s and 7.5 to 8.0 s she only points while the seller stays seated, so those are not counted |
| Q20 red bicycle beside the pink bench | absent | V1 every 2 s |

### Frozen baseline

The checkpoint 2 code was run unchanged on all 20 queries (git tag `stage3-frozen-baseline`,
commit a0a0f3a; `experiments/stage3_baseline/`). It always answers FOUND, so every absent
query becomes a false match:

| Subset | Correct | Wrong place | False match on absent | Right decisions |
|---|---|---|---|---|
| Q01 to Q13 | 8 | 5 | - | 8/13 |
| Q14 to Q20 | 1 (Q19) | 2 (Q15, Q17 answered in V4) | 4 (Q14, Q16, Q18, Q20) | 1/7 |
| All 20 | 9 | 7 | 4 | 9/20 |

The absent queries do not score lower than real ones: Q14 (0.307) and Q16 (0.308) beat
most correct answers, and Q16's frame is the white bus. A plain score threshold cannot work.

### Rejection rule: leave-one-word-out evidence

After the normal search, each content word of the query is removed in turn and the best
frame is scored again (`retrieval/rejection.py`). support(word) = score(full query) -
score(query without the word). A word the frame shows lowers the score when it is removed;
a word the frame contradicts raises it. For Q16 at the white bus, removing "yellow" raises
the score by 0.019, so "yellow" has support -0.019 and is the weakest word.

Four signals were measured for every query: `top_score`, `peak_z` (how far the best frame
stands above all 480 frames), `min_support` (the weakest word) and `mean_support`. A rule is
one signal and a threshold, chosen by `retrieval/calibrate.py` for the best balanced accuracy
(the mean of the share of answers to keep that are kept and the share of answers to reject
that are rejected), so rejecting everything scores 0.5, not well.

### Calibration attempt 1, rejected

The first calibration set was 20 queries written for this purpose (`eval/calibration_queries.json`):
10 things visible in the clips (the boom lift, the bleachers, the lockers) and 10 absent
ones (a dog under a bench, a police car, a skateboarder in the gym). It chose
`mean_support < 0.00428` (0.85 on calibration). On the 20 official queries it gave 6 right
decisions against the baseline's 9: it rejected Q16, Q18 and Q20 but lost six correct
answers (Q04, Q05, Q06, Q07, Q12, Q19). The calibration positives were large, whole-scene
objects that CLIP agrees with easily; the official queries describe small objects and
actions, whose words get lower support even when the frame is right. Results kept in
`experiments/stage3_rejection/v1_own_set_only/`.

### Calibration attempt 2, used

Two changes:

1. The target is whether the answer is trustworthy, not whether the object exists. An
   answer is "keep" only when the evidence exists and the top frame shows it (inside a
   labelled window, or in the named clip for the author's queries). Absent queries and
   wrong-place answers are "reject", since returning them is a false match. Two of the
   author's own present items (C01, C02) were answered from the wrong clip, so they count
   as "reject".
2. Calibration set: the 20 author queries plus Q01 to Q13, whose labels were checked in
   earlier stages (33 items: 16 keep, 17 reject). Q14 to Q20 are the held-out set: never
   used to fit the threshold.

Disclosure: the decision to change the calibration was made after seeing attempt 1 fail on
all 20 queries, Q14 to Q20 included. No threshold or word list was set by looking at
Q14 to Q20, and their per-query signals were first printed after the final run.

| Signal | Threshold | Balanced accuracy | Keep answers kept | Reject answers rejected |
|---|---|---|---|---|
| top_score | 0.2941 | 0.660 | 7/16 | 15/17 |
| peak_z | 1.905 | 0.643 | 14/16 | 7/17 |
| **min_support** | **-0.01408** | **0.704** | **15/16** | 8/17 |
| mean_support | 0.0046 | 0.664 | 9/16 | 13/17 |

Rule used: **NOT_FOUND when the weakest content word has support below -0.01408**, that
is, when removing one word of the query raises the best frame's score by more than 0.014.
Saved to `retrieval/rejection_rule.json` and loaded by `main.py search` by default
(`--no-reject` restores the checkpoint 2 behaviour). The separation is modest (0.704), and
the threshold sits only 0.04 standard deviations from the nearest calibration value, so it
is fragile; it was kept because it gave up the fewest correct answers.

### Results

`python -m retrieval.check_answers`, `experiments/stage3_rejection/comparison.json`:

| Subset | Setting | Correct | Wrong place | Missed | False match | Correct NOT_FOUND | Right decisions |
|---|---|---|---|---|---|---|---|
| Q01 to Q13 (calibration) | baseline | 8 | 5 | 0 | - | - | 8/13 |
| | attempt 1 | 3 | 1 | 9 | - | - | 3/13 |
| | **final** | 7 | 3 | 3 | - | - | 7/13 |
| Q14 to Q20 (held out) | baseline | 1 | 2 | 0 | 4 | 0 | 1/7 |
| | attempt 1 | 0 | 0 | 3 | 1 | 3 | 3/7 |
| | **final** | 1 | 2 | 0 | 1 | 3 | **4/7** |
| All 20 | baseline | 9 | 7 | 0 | 4 | 0 | 9/20 |
| | **final** | 8 | 5 | 3 | 1 | 3 | **11/20** |

From baseline to final:

- False matches rejected: Q16, Q18, Q20 (held out), and the wrong-place answers to Q01 and
  Q08 are withheld (calibration set).
- Genuine match lost: Q05 (calibration set).
- False match kept: Q14. Wrong places kept: Q10, Q11, Q13, Q15, Q17.

### Visible evidence (`experiments/stage3_rejection/contact_sheet.jpg`)

| Query | Final answer | Weakest word (support) | What the frame shows |
|---|---|---|---|
| Q16 yellow school bus | NOT_FOUND | yellow (-0.019) | the best frame was the white bus (V2 15.0 s) |
| Q18 yellow motorcycle helmet | NOT_FOUND | yellow (-0.016) | the best frame was the locker hallway (V4 48.0 s) with nobody in a helmet |
| Q20 red bicycle by the pink bench | NOT_FOUND | bicycle (-0.019) | the best frame was V2 35.5 s, the cyclist in the parking lot, not the waiting room |
| Q14 cyclist on the gym floor | V3 50.0 s, kept | wooden (-0.010) | a person walking on the gym floor; "cyclist" and "riding" both have positive support, so CLIP takes a walking person as partly a cyclist |
| Q19 exchange, customer in sunglasses | V4 52.0 s, kept, correct | sunglasses (-0.011) | the customer at the table at the end of the exchange |
| Q15 sign on a black pole | V4 54.0 s, kept, wrong clip | sign (-0.011) | the locker hallway; the sign is in V1. The rule saw the doubt but not enough |
| Q17 light handbag on a black bench | V4 54.0 s, kept, wrong clip | handbag (-0.008) | the locker hallway; the handbag is in V1 |
| Q05 pedestrian after the bus and bicycle are gone | NOT_FOUND, lost | foreground (-0.016), bicycle (-0.015) | the right frame, rejected because the query names things that must be absent |

Q05 is a structural limit of this rule: words inside "after the bus and bicycle are gone"
describe things that should not be in the frame, so a correct frame contradicts them.
Handling that needs the query split into a target and a time condition, which is the
temporal work planned for Checkpoint 4.

### Cost

Indexing is unchanged. The evidence test scores the best frame again for every content
word (5 to 10 extra prompts per query, each encoded twice with `focus` pooling). Searching
all 20 queries with the test took 13.6 s on the laptop CPU, about 0.68 s per query,
against about 69 ms per query (warm p50) for ranking alone. The prompts are encoded query by
query; encoding all of them in one batch is the first optimisation for Checkpoint 4.

### Limits

- 33 calibration items is small; the threshold is close to several calibration values.
- Q14 to Q20 labels were drafted with the AI assistant and still need the author's check.
- The rule judges words one at a time, so it cannot reject a query whose words are each
  plausible but whose combination is false (Q14: a walking person on a wooden gym floor).
- Wrong-place answers whose words are all weakly supported (Q15, Q17) are kept; they are
  retrieval errors more than rejection errors.

### After the checkpoint 3 commit: place routing (tried, kept optional)

After checkpoint 3 was committed we compared it with another candidate's public Stage 3
(github.com/usaidm291/-semantic-video-retrieval, commit e067f33, read only after our commit).
On our labels it makes the right decision on all 20 queries, mainly through checks triggered
by particular wording ("bright/vivid/neon" + a colour, a named room, "exchange across ... as
... reaches"). We tried the one idea that does not depend on wording, with our own code:

- **Place routing** (`--route`): the words after the first place marker ("on", "near",
  "in the", "across", ...) are scored against every full frame; if one clip beats the next
  by 0.01, the search stays inside that clip.
- **Place conflict**: if the target phrase scores clearly higher anywhere else than inside
  the routed clip, the answer is NOT_FOUND.
- **Time clauses**: words after "after/before/until/once" are dropped from the evidence
  test and the place phrase. This change is kept in the default too; Q05's weakest word is
  then "foreground" (-0.0162), so the default answer is unchanged.

The conflict limit and the evidence threshold were fitted together on the same 33
calibration items. These choices were made after seeing all 20 results, so no query is
held out here. Results (`experiments/stage3_routing/`):

| Setting | Correct | Wrong place | Missed | False match | Correct NOT_FOUND | Right decisions |
|---|---|---|---|---|---|---|
| Checkpoint 3 (default) | 8 | 5 | 3 | 1 | 3 | 11/20 |
| Routing + conflict | 9 | 2 | 5 | 2 | 2 | 11/20 |

Routing fixed Q05 and rejected Q14 (the cyclist is only in the parking lot: conflict gap
0.046). It lost Q16 and Q18 again, because fitting two values at once switched the evidence
signal from `min_support` to `peak_z` (calibration 0.752 against 0.704, on 33 items). The
place step itself was unreliable: "the waiting room" was matched to the locker hallway (C01,
N02, Q15 routed to V4) and "a black bench beside a seated person" to the gym (Q17), and the
conflict test rejected correct places for Q08 and Q13 because unrelated objects in other
clips scored higher than the target. With ViT-B/32 the place words do not separate the four
scenes well enough, so routing stays off by default; checkpoint 3's rule remains the default
(`retrieval/rejection_rule.json`), and the routed rule is kept in
`experiments/stage3_routing/rejection_rule.json`.

### After the checkpoint 3 commit: a stronger model picks the frame, B/32 checks the words

Most remaining errors were wrong frames, not wrong rejections, so the next change was the
model. CLIP ViT-B/16 (OpenAI weights, `timm/vit_base_patch16_clip_224.openai`, revision
977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d, 598,516,980 bytes, SHA-256 4b869929...) splits a
224 px image into 196 patches instead of 49, so small objects and people cover more patches.

**Ranking** (`retrieval/evaluate.py`, the 16 queries with a visible answer,
`experiments/model_b16/evaluation.json`):

| Model and pooling | hit@1 | hit@5 | MRR | Min margin |
|---|---|---|---|---|
| B/32 + tiles, `full` | 7/16 | 9/16 | 0.489 | -0.034 |
| B/32 + tiles, `focus` (checkpoint 3) | 9/16 | 9/16 | 0.575 | -0.035 |
| **B/16, `full` (full frame only)** | **12/16** | **13/16** | **0.784** | -0.010 |
| B/16 + tiles, `focus` | 8/16 | 10/16 | 0.548 | -0.026 |

B/16 on the whole frame ranks a correct frame first for Q01 to Q11 and Q17; it misses Q12
(rank 4), Q13 (48), Q15 (8) and Q19 (7). Tiles and `focus` pooling, which helped B/32, make
B/16 worse, so B/16 needs no tiles. The pooling was chosen on these same 16 queries.

**Rejection with B/16 alone does not work.** On the 33 calibration items no signal beats
answering everything by more than one item (best balanced accuracy 0.587); the rule
calibration chose (`top_score < 0.2906`) rejected 14 of 20 queries (5/20 right,
`experiments/model_b16/answers_full.json`). B/32's word test separated much better (0.704).

**So the two models are combined.** B/16 picks the frame; B/32 runs the leave-one-word-out
test at that same frame (both indexes sample the same 480 frames; `check_same_frames`
refuses to run if they differ). Two versions of the B/32 check were compared, with the
choice fixed before looking at the results: the higher calibration score wins, the cheaper
one on a near tie.

| B/32 check | Calibration (33 items) | Rule | Right decisions on all 20 |
|---|---|---|---|
| **with tiles (`focus`)** | **0.785** (16/20 kept, 10/13 rejected) | `min_support < -0.01187` | **13/20** |
| full frame only | 0.687 (9/20 kept, 12/13 rejected) | `min_support < -0.00933` | 8/20 |

| Subset | Checkpoint 3 | Two models |
|---|---|---|
| Q01 to Q13 | 7/13 | 10/13 |
| Q14 to Q20 | 4/7 | 3/7 |
| All 20 | 11/20 (8 correct, 5 wrong place, 1 false match) | 13/20 (10 correct, 3 wrong place, 1 false match) |

Per query against checkpoint 3: Q01, Q08, Q10, Q11 become correct (B/16 finds the waiting
room, the gym's dispensers, the red top and the person bending over a bag). Q12 and Q19 are
lost to wrong times (V3 53.0 s, outside 43 to 47 s; V4 23.0 s, before the exchange). Q17 is
lost to a rejection: B/16 finds the handbag in V1 at 6.5 s, but "light-colored" has support
-0.0157 at that frame. Q15 moves from a wrong clip to NOT_FOUND. Q16, Q18 and Q20 are still
rejected for the right word ("yellow", "yellow", "bicycle"); Q14 is still a false match.
Three snack-table queries (Q09, Q13, Q19) all land on V4 23.0 s, which suggests B/16 takes
that frame as "the snack table" in general.

Disclosure: trying B/16 and combining the models were both decided after seeing all 20
results, so no query is held out for this change. The thresholds were fitted only on the
33 calibration items (the author's 20 plus Q01 to Q13).

**Reproduced with the default commands.** A clean rebuild with
`python main.py index --videos videos --out index_v2`, then `calibrate` and `search` with
their defaults, gave the same rule (`min_support < -0.01187`, 0.7846) and byte-identical
answers to the trial run (`experiments/stage3_two_models/`).

**Cost** (laptop CPU, four one-minute clips; the two-model column is the clean rebuild):

| | Checkpoint 3 | Two models (default) |
|---|---|---|
| Indexing | 176.1 s + 2.3 s load | 255.1 s in total: B/16 89.6 s + 1.8 s load, B/32 with tiles 161.6 s + 2.1 s load |
| Index size | 6.9 MB | 1.0 MB + 6.9 MB |
| Model download | 605 MB | 605 MB + 599 MB |
| Model load at search | 2.3 s | 4.2 s |
| Warm query p50 / p95 (ranking) | 68.9 / 87.5 ms | 43.3 / 51.6 ms |
| All 20 queries with the word test | 13.6 s | 11.8 s |

Ranking is faster because B/16 scores one view per frame instead of seven. Indexing is
about 1.4 times slower because both models encode every frame, and the frames are decoded
twice. Encoding the B/32 views only once per frame and decoding once for both models are
the next savings.

Defaults now: `main.py index` builds the B/16 index and the B/32 evidence index in
`OUT/evidence`; `main.py search` uses `--pooling full` and finds `INDEX/evidence` on its
own; the rule in `retrieval/rejection_rule.json` was recalibrated with
`python -m retrieval.calibrate --index INDEX --extra-ids Q01-Q13`. `--no-evidence`,
`--model ViT-B-32-quickgelu --tiles 2x3` and `--pooling focus` give back the earlier setups.

### Reworded queries and the other candidate's triggers

Both systems were checked on wording neither was tuned on.

**Ours on reworded queries** (`eval/paraphrase_queries.json`, written after all tuning:
five official queries reworded, labels copied from the originals, and five reworded absent
queries; `experiments/stage3_two_models/paraphrase_*`): 5/10 right decisions. ViT-B/16 put
the top frame in a labelled window for all five present queries, but the word test rejected
three of them, twice because of a scenery word: "bench" (-0.013) for the camouflage
backpack, "table" (-0.014) for the orange chips, and "bun" (-0.030) for the person bending
over a bag. Three of the five absent queries were rejected ("yellow", "bike", "yellow");
a red bike by the pink bench (V2 31.5 s, a cyclist) and a dog on the gym floor were not.
The search generalises to new wording; the rejection step is the weak part.

**The other candidate's Stage 3 checks** (commit e067f33) start only on particular
wording: "bright/vivid/neon" + a colour, "in/inside/of/at" + up to two words + a place noun,
and "exchange/handoff across ... as ... reaches/passes". Applying their three regular
expressions to text alone (no model needed): none of them starts for any of the five
reworded absent queries above, and for 4 of our 10 absent calibration queries ("through
the waiting room", "through the parking lot", "across the gym floor", "down the
locker-lined hallway"). Their README states that queries without a recognised constraint
keep the Stage 2 answer, which is always FOUND. On the official 20 their answers are all
correct on our labels (20/20 against our 13/20).

A second reworded set, `eval/paraphrase2_queries.json` (SHA-256 eaada199...2fda7f) and
`eval/paraphrase2_truth.json` (96d777c4...ca3c1b9), was written before the next change was
run, so that change can be tested on wording it was not designed on.

### Word test on object words only (kept; no measurable change on new wording)

The reworded queries showed scenery words ("bench", "table") rejecting correct frames, so
the word test can now use only the target phrase (the words before "on", "near", "beside"
and similar). `retrieval/calibrate.py` fits both word sets on the same 33 items and keeps
the better one, with "target" winning a tie; this rule was fixed before the run.

| Word set | Rule | Calibration (33 items) |
|---|---|---|
| all words | `min_support < -0.01187` | 0.7846 (16/20 kept, 10/13 rejected) |
| **target words** | `min_support < -0.01109` | 0.7846 (16/20 kept, 10/13 rejected), wider gap |

| Test | All words | Target words |
|---|---|---|
| Official 20 | 13/20 | 13/20 (same answer for every query) |
| First reworded set (P01 to P10; motivated the change) | 5/10 | 6/10 (P02, the camouflage backpack, now kept) |
| **Second reworded set (R01 to R10; written before the run)** | 7/10 | 7/10 (same answer for every query) |

On the untouched second set the system makes the right decision on 7 of 10 reworded
queries: 3 of 5 real ones found (R02 pink bench, R04 waiting room, R05 red top left of the
chairs; R01 cyclist and R03 drink dispensers rejected) and 4 of 5 absent ones rejected
(purple car, cat on the snack table, umbrella, green bicycle; a person pushing a stroller
through the gym was answered with V4 29.0 s). The change is kept because it lost nothing
anywhere and it stops scenery words from deciding alone, but it is not a measured gain on
new wording. Results in `experiments/stage3_target_words/`.

## Checkpoint 4 work: diagnosis of the remaining misses

`python -m retrieval.score_curve` writes every frame's score for chosen queries
(`experiments/stage4_diagnosis/curves.json`); `score_curves.png` plots them per video with
the labelled moment shaded.

| Kind | Queries | What the curves show |
|---|---|---|
| Search right, word test wrong | Q05, Q17 | the labelled clip leads (Q17's V1 line is above the other clips for all 60 s) and the chosen frame is inside the window; the word test then rejected it. Q17's chosen frame (V1 6.5 s) is a one-frame spike |
| Actions | Q12, Q13, Q19 | Q12: a bump at the labelled time, ranked 4th, the chosen frame 1 s from the second window. Q19: a small bump (rank 7). Q13: no change at all when the seller gets up (rank 48) |
| Scenes the model does not separate | Q15, Q14 | Q15: V1 and V4 stay within about 0.01 of each other for the whole clip, V4 wins by 0.003. Q14: the gym clip scores high for the whole query regardless of "cyclist" |

Smoothing the ranking scores over ±1 to ±3 frames, tried offline on these curves, made
Q15 and Q19 rank much worse (8 to between 20 and 37; 7 to between 17 and 29) and moved Q12
(4 to between 3 and 5) and Q13 (48 to between 42 and 48) only a little, so plain smoothing
is not a fix. Across the three test sets
the most frequent error is a real answer rejected by the word test (Q05, Q17, P03, P05,
R01, R03), so that is the next change.

### Step 2: word test averaged over neighbouring frames (kept)

The word test now scores the chosen frame and the sampled frames 0.5 s either side (same
clip) and averages them (`neighbours=1` in the rule), so one unusual frame does not decide.
Recalibrated on the same 33 items: `words=target`, `min_support < -0.01258`, balanced
accuracy 0.8096 (17/20 kept, 10/13 rejected) against 0.7846 before. The keep rule was fixed
before the run: at least as many right decisions on the untouched third reworded set, and
no loss on the other three sets together.

| Set | Before | After | Changes |
|---|---|---|---|
| **Third reworded set (S01 to S10, committed in c0c9965 before the run)** | 7/10 | **8/10** | S05 (red fire hydrant) now kept |
| Official 20 | 13/20 | 13/20 | Q17 (handbag) kept; Q18 (yellow helmet) now answered at V4 57.0 s |
| First reworded set | 6/10 | 6/10 | P03 (orange chips) kept; P07 (bike on the gym floor) now answered |
| Second reworded set | 7/10 | 7/10 | no change |

Three wrongly rejected real answers came back (Q17, P03, S05) and two absent queries
are now answered (Q18, P07). Over all 50 queries: 34 right against 33. The averaging and
the slightly lower threshold both move in the same direction, and this run cannot separate
their effects. Results in `experiments/stage4_neighbours/`.

After this step the 16 errors over the 50 queries are evenly split: 5 wrong place or time
(Q12, Q13, Q19, S02, S04), 5 real answers rejected (Q05, Q15, P05, R01, R03) and 6 absent
queries answered (Q14, Q18, P07, P08, P10, R07).

### Step 3: ViT-L/14 to pick the frame (tried, not adopted)

ViT-L/14 (OpenAI weights, `timm/vit_large_patch14_clip_224.openai`, revision 18d0535469bb...,
1.71 GB) was indexed as the ranking model (`index_l14`, full frames) with the same B/32
evidence index, and the rule was recalibrated on the same 33 items. The keep rule was fixed
before the run: more right decisions than the current system on a new untouched reworded set
(T01 to T10, `eval/paraphrase4_*`, committed in 7c48da0 before the run) and no loss over the
official 20 plus the three earlier sets.

| | Current (B/16 ranks) | ViT-L/14 ranks |
|---|---|---|
| Indexing (ranking model only) | 89.6 s + 1.8 s load | 366.7 s + 73.6 s load |
| Ranking: hit@1 / hit@5 / MRR (16 labelled queries) | **12/16** / 13/16 / **0.784** | 9/16 / 13/16 / 0.669 |
| Calibration (33 items) | 0.810 (`min_support`) | 0.724 (`mean_support < 0.0018`) |
| Official 20 | **13/20** | 7/20 |
| First / second / third reworded sets | **6/10, 7/10, 8/10** | 2/10, 5/10, 5/10 |
| Fourth reworded set (T, untouched) | 3/10 | **5/10** |

ViT-L/14 wins on the untouched T set (it rejects the motorcycle, the person sleeping on the
gym floor and the cowboy hat) but loses 15 right decisions over the other 50 queries, so the
keep rule rejects it. It ranks some queries much better (Q15 sign: rank 1 against 8; Q13
getting up: 4 against 48) and others much worse (Q08 dispensers: 51 against 1; Q11 bending
over a bag: 29 against 1), and its scores separate keep from reject worse on the calibration
items, so its rule rejected most real answers. Results in `experiments/stage4_l14/`.

**The current system on the T set** (its first contact with these queries): 3/10. It found
the bus and the drink dispensers, missed three real ones (someone reaching for drinks, a
person bent over a bag, the waiting area, the last rejected by the word test), put the small
sign in the hallway again, and answered three of four absent queries (a motorcycle between
the cars, a person sleeping on the gym floor, a cowboy hat at the snack table). Over the
three sets that were untouched when first run, the current system makes 18 of 30 right
decisions (7/10, 8/10, 3/10); results on ten queries vary a lot from set to set.

### Step 4: prompt templates and an object check (tried, not adopted)

- **A, prompt templates** (`--prompt-mode ensemble`): each query is encoded as "a photo
  of ...", "a CCTV camera image of ...", "a surveillance video frame showing ...", "a
  security camera view of ..." and "a blurry photo of ...", and the embeddings are averaged,
  as in the CLIP paper's prompt ensembling.
- **B, object check** (`calibrate --object-check`): `object_z` measures how far the target
  phrase alone (without its scenery) stands out at the chosen frames compared with all
  frames, in standard deviations; a lower limit on it is fitted together with the word-test
  threshold on the same 33 items, and left off if it does not help there.

Keep rules fixed before the run: A is kept only if the untouched fifth reworded set (U01 to
U12, committed in 8127cd5 before the run) does not get worse and the other 60 queries
together do not get worse; B is then judged the same way against whichever of current and A
won. All four setups were scored with `retrieval/run_sets.py`.

| Setup | Calibration | official | P | R | S | T | **U (untouched)** | All 72 | Search, 20 queries |
|---|---|---|---|---|---|---|---|---|---|
| **Current** (caption, word test) | 0.810 | 13 | 6 | 7 | 8 | 3 | **11/12** | 48 | 7.7 s |
| A: templates | 0.744 | 10 | 2 | 3 | 6 | 4 | 8/12 | 33 | 41.3 s |
| B: object check | 0.862 | 12 | 7 | 8 | 8 | 3 | 10/12 | 48 | 8.7 s |
| A + B | 0.814 | 15 | 7 | 6 | 8 | 4 | 10/12 | 50 | 61.6 s |

A fails its rule (U 8/12). B fails its rule against the current system (U 10/12 against
11/12), although it is one better over the other 60 queries. A + B is the best on the
official 20 (15/20) and overall (50/72), but it also scores 10/12 on U, and the official
figure is partly in-sample: Q01 to Q13 are calibration items for every setup. It is also
eight times slower to search. None is adopted; the current system stays. Both options stay
available (`--prompt-mode ensemble`, `calibrate --object-check`). Results in
`experiments/stage4_current/`, `stage4_templates/`, `stage4_object/`,
`stage4_templates_object/`.

Over the four reworded sets that were untouched when first run, the current system makes 29
of 42 right decisions: 7/10 (R), 8/10 (S), 3/10 (T), 11/12 (U).

### Step 5: fusing the two models' rankings (tried, not adopted)

Each model's frame scores are standardised per query (how far a frame stands above that
query's mean, in standard deviations) and averaged with equal weight, fixed in advance
(`calibrate --fuse 0.5`); the word test was recalibrated on the same 33 items
(`words=target`, `min_support < -0.01267`, 0.732). Keep rule fixed before the run: no worse
on a new untouched set V (V01 to V12, committed in cdc0d59 before the run, four of its six
real queries describe actions) and no worse over the other 72 queries.

| Setup | official | P | R | S | T | U | **V (untouched)** | All 84 |
|---|---|---|---|---|---|---|---|---|
| **Current** | 13 | 6 | 7 | 8 | 3 | 11 | **3/12** | 51 |
| Fused ranking | 10 | 6 | 6 | 9 | 2 | 8 | 1/12 | 42 |

Not adopted. B/32 with tiles pulls several frames to the wrong moment (the red top in the
gym, the person crouching over a bag) and the combined scores separate keep from reject
worse on the calibration items.

**The current system on V** (its first contact with these queries): 3/12. It found the bus
and the red top; the four action queries failed (reaching and crouching rejected; getting
up and the hand-over at the wrong time, V4 0.0 s and 23.0 s), and five of the six absent
queries were answered: a yellow taxi (V2 13.5 s), a person jogging on a treadmill (V3, where
"treadmill" sits in the scenery part the word test no longer checks), a child sitting on the
snack table, a man mopping the waiting room (answered in the V4 hallway) and a police
officer by the lockers. Over the five sets that were untouched when first run, the current
system now makes 32 of 54 right decisions (7/10, 8/10, 3/10, 11/12, 3/12): the rejection of
absent queries is the least reliable part on new wording (15 of 25 absent queries rejected).

The object check from step 4 was frozen before V existed, so it was also run on V
(`experiments/stage5_object/`), with the rule fixed beforehand that it is adopted only if it
makes more right decisions than the current system on U and V together. It made 4/12 on V
(current 3/12) and 10/12 on U (current 11/12): 14 against 14, so it is not adopted
(52/84 against 51/84 overall).

### Step 6: refitting the rule on a larger calibration set

Every change since step 2 has landed within one query of the current system on unseen
sets, and the weakest part, rejecting absent queries on new wording (15 of 25), is fitted on
33 calibration items with only 13 that should be rejected. The six reworded sets P to V have
each served once as an untouched test, so they now join the calibration set (97 items),
and the word set and the object check are chosen there too. The result is judged on a new
untouched set W (`eval/paraphrase7_*`, six real and eight absent queries, committed before
the run). Rule fixed beforehand: adopted only if it makes at least as many right decisions
on W as the current system and no fewer on the official 20; P to V no longer count as tests.

Result (`experiments/stage6_current/`, `experiments/stage6_bigcal/`): refitted on 97 items
(47 to keep, 50 to reject), calibration chose `words=target`, `min_support < -0.01142` and
the object check `object_z < 0.2061`, balanced accuracy 0.742 on those 97 items.

| Setup | official | **W (untouched)** | P to V (now calibration, in-sample) | All 98 |
|---|---|---|---|---|
| **Current** | 13 | **4/14** | 38 | 55 |
| Refitted on 97 items | 12 | 4/14 | 41 | 57 |

Not adopted: equal on W, one fewer on the official 20. Both setups give the same answer for
every W query: the bus, the cyclist and the pink bench are found; the snack table, the
hydrant and the waiting room are wrongly rejected; and seven of the eight absent queries are
answered (a white van on the grass, basketball in the gym, a stroller at the snack table, a
man in a red cap, a motorbike, a ladder, an orange traffic cone; only the dog on the bench is
rejected).

**What this says.** With three times the calibration data the rule fits the old sets
better (in-sample) but decides W exactly as before, so more data is not the missing piece:
at the frame the search picks, CLIP's word-by-word evidence does not tell an absent object
from a present one reliably when the rest of the scene matches. Over the six sets that were
untouched when first run (R, S, T, U, V, W), the current system makes 36 of 68 right
decisions: 20 of 35 real queries answered at a labelled moment and 16 of 33 absent queries
rejected. It rejects absent things reliably only when the query names a property the frame
contradicts (a colour, mostly). A check that looks for the object itself, such as an
open-vocabulary detector run on the chosen frames, would be the next real step; it needs
the frames at search time and adds a model, so it is left for later.

## Checkpoint 4 (Stage 4)

### New queries and the frozen baseline

Q21 to Q24 were labelled from zoomed frame strips (every 0.5 to 1 s) of V2, V3 and V4
(`eval/ground_truth.json`, `checked_by_author` false): Q21 V2 46.0-52.5 s, Q22 V2 18.0-21.0 s
(the bus covers the lift's base; the cyclist first appears at about 28 s), Q23 V4 36.0-59.5 s
(she bends over the bag at 26-35 s; she also stood with the backpack on at 17-24.5 s, before
bending, which is why the order matters), Q24 V3 47.0-55.5 s. The Stage 3 system was then run
unchanged on all 24 public queries and committed (0c22ed4, `experiments/stage4_baseline/`):
**15/24 right decisions**; Q21 and Q22 right, Q23 and Q24 at the wrong moment.

### Step 1: event order (`retrieval/order.py`)

A query that names two moments ("X after Y", "X, before Y", "After Y, X", also "once" and
"until") is split into the event to show and the condition event. Both are scored on every
frame with the ranking model. In each video the condition's run is the stretch around its
best smoothed frame that stays at least halfway between the video's median and that best
score, with dips of up to 1 s allowed. Arrival verbs (arrives, appears, drives in, puts on,
stands up) take the run's start as the moment, leaving verbs (is gone, has left, rides off)
its end, with "X and Y are gone" giving each subject its own run, and other actions use the
end for "after" and the start for "before". Only frames on the asked-for side may answer; the
video with the highest best-allowed main score plus condition peak (both z-scores over all
frames) is chosen. The word test then checks the main event's words only, and ignores time
words such as "again". Both settings (halfway, 1 s) were fixed before any order query ran.

Test: a new set X (`eval/order_*`, 10 queries on V2, V3 and V4; two ask for an event on the
wrong side of the other, so NOT_FOUND is right) was committed before any order code ran
(1dc0057). Keep rule, fixed beforehand: keep only if X improves and the official 24 do not
fall below 15. It was written by the same assistant that wrote the parser, so it is not a
fully independent test.

| Setup | official 24 | **X (untouched)** |
|---|---|---|
| Without event order (`--no-order`) | 15 | 1/10 |
| **With event order** | **17** | **3/10** |

Kept and made the default (`experiments/stage4_order_off/`, `experiments/stage4_order/`).
Q05 (now searched with "a pedestrian walking left across the foreground" only, 52.0 s) and
Q23 (39.0 s, after the bending run that ends at 35.0 s) became right; Q22 stays right (the
cyclist's run starts at 30.0 s, the answer is 18.0 s).

What still goes wrong, from the saved runs and choices per video (`*details.json`):
- **Wrong video from scene likeness (Q24, X05, X06).** "Someone in light blue ... at the drinks
  table" scores high in every V4 frame (the hallway seller wears a blue shirt behind a table
  of drinks), so V4's condition peak (z 2.19) beats V3's, where the event really happens.
  The condition term measures how much a video looks like the condition, not whether the
  condition happens in it.
- **Late onset of a long state (Q24).** In V3 the light-blue person reaches the table at about
  43 s, but the run found is 52.5-59.5 s, around the best-scoring frames.
- **Right side of the event, wrong frame inside it (X01 30.5 s for 31-38 s, X08 54.0 s for
  48-53 s, X10, X03).** Ranking within the allowed frames is CLIP's usual imprecision.
- **Wrong-order query accepted (X04).** The bus query is answered at 52.0 s, after the cyclist,
  where there is no bus; its weakest word support (-0.01229) passed the threshold (-0.01258)
  by 0.0003. X09 was rejected correctly.

### Step 2: choosing the video by how much the condition rises (`--order-condition`)

Step 1 credited a video for the condition's highest z-score, which rewards scene likeness
(the V4 seller behind a table of drinks for "someone in light blue at the drinks table").
The change credits the condition's rise within the video instead: its smoothed peak minus the
video's median, in standard deviations of the condition's scores over all frames. A new
order set Y (`eval/order2_*`, 9 queries, two of them wrong-order absent) was committed before
the change was written (bf40640); X motivated the change, so Y decides. Keep rule, fixed
beforehand: no fewer right decisions than "peak" on Y and on the official 24, and more on
the two together.

| Video credit for the condition | official 24 | X (used) | **Y (untouched)** |
|---|---|---|---|
| Peak z-score (step 1) | 17 | 3/10 | 1/9 |
| **Rise within the video ("contrast")** | **18** | 3/10 | **1/9** |

Kept and made the default (`experiments/stage4_video_peak/`, `experiments/stage4_video_contrast/`):
Q24 is now right (V3 54.0 s), but only just (V3 1.52 against V4 1.44), and Y is unchanged.

**Y shows that event order is weak on new wording (1/9).** Only Y01 (the coach before the
bike) is right. Reading every Y query's chosen video, condition run and event time
(`Y_details.json`):
- *Wrong video from the main event itself* (Y04, Y07): "a person in black standing at the
  drinks table" and "a man in a dark jacket walking across the waiting room" score higher in
  the hallway (V4) than in the gym or the waiting room.
- *Condition not found* (Y05): "the woman in the scarf has walked up to the snack table"
  peaks at 0-0.5 s, and "walked up to" is not in the arrival list, so it was treated as an
  action.
- *Right side of the event, wrong frame* (Y03 25.0 s for 26-42 s, Y06 5.0 s with the seller
  still seated), and right answers rejected by the word test (Y02, Y04, Y06, Y07).
- *Wrong-order absents answered* (Y08, Y09): the word test checks the main event's words,
  which a frame before the coach or in the wrong clip can still match.

The order step is right only when CLIP already ranks the main event well. It does not make
CLIP better at people, clothes or actions. Over X and Y together the untouched order queries
score 4/19.

### Step 3: one measured speed improvement (trimmed text pass)

**Bottleneck.** In repeated search, almost all of a query's time is text encoding: the
ranking model encodes the query (and, for order queries, the main and condition events),
and the word test encodes the query again with each target word left out, 5 to 10 texts per
query. open_clip runs CLIP's text transformer over all 77 token positions, but our texts
are 10 to 30 tokens long, so most of that work is on padding.

**Change** (`retrieval/encoder.py`, default; `--full-text-pass` restores the old pass). The
text transformer runs only over the positions the longest text in the batch needs. This
cannot change the result: CLIP's text transformer is causal (each position attends only to
itself and earlier positions) and the text embedding is read at the end-of-text token, so
the padding after it never reaches the output. The first call checks this against
open_clip's own `encode_text` on two probe texts and falls back to the full pass if they
differ by more than 1e-4; both models measured a difference of exactly 0.0.

**Measurement** (`python -m retrieval.benchmark`, `experiments/stage4_bench/`): same laptop
(AMD Ryzen, 12 logical CPUs, 6 PyTorch threads, CPU only, Windows build 10.0.26300, Python 3.11.18,
torch 2.16.0+cpu, open_clip 4.3.0), same index (`index_v2`), same 24 public queries
(SHA-256 recorded in the report), same frames, resolution and settings; only the text pass
differs. Warm: one warm-up pass, then three passes of all 24 queries, each query timed alone
from its text to the final decision (prompt, both text encoders, frame scoring, event
order, word test, rule). No caching: frame embeddings stay in memory as in `main.py`, and
nothing computed for a query is kept for the next one. Cold start: a fresh
`python main.py search` process answering Q01 (imports, both models and indexes loaded, one
search with the word test, answers written), median of two runs.

| | Baseline (77-token pass) | **Trimmed** | Change |
|---|---|---|---|
| Indexed frames | 480 (+ 480 x 7 views in the evidence index) | same | - |
| Index build (recorded in the manifests) | 255.1 s (B/16 91.5 s, B/32 with tiles 163.7 s) | same | - |
| Index size on disk | 7.92 MB | same | - |
| Cold start, first answer | 12.25 s | 13.58 s | +1.3 s |
| Warm p50 per query | 416.7 ms | **147.0 ms** | 2.8x faster |
| Warm p95 per query | 804.2 ms | **266.3 ms** | 3.0x faster |
| One pass of 24 queries | 11.6-11.7 s | 3.8 s | 3.1x faster |

**Evidence quality.** None lost: all 24 answers are identical (`check_answers`), and over
all ten labelled sets (121 queries) every answer file is byte-for-byte the same with either
pass (`experiments/stage4_sets_full/`, `experiments/stage4_sets_trimmed/`), 64 right
decisions both ways; running all sets took 45.6 s before and 16.0 s after.

**Trade-off.** Cold start is 1.3 s slower. The trimmed path runs its one-time check (two
probe texts encoded both ways per model) and PyTorch prepares kernels for each new sequence
length the first time it sees it, which a single cold query pays for without benefiting
from the faster later queries. Indexing is untouched: it is still the largest one-off cost
(255 s for four minutes of video, 64% of it the B/32 tile views).

### Step 4: an object detector as a second check (tried, not adopted)

CLIP's word test cannot reject an absent object in a matching scene (Q14 "a cyclist ...
in the gym", Q18 "a yellow motorcycle helmet" in the hallway). A detector has to place a box
on the object, so it was tried as a veto after the word test: OWL-ViT B/32
(`google/owlvit-base-patch32`, Minderer et al. 2022, via Hugging Face transformers 5.27.1)
looks for the query's object phrases (`retrieval/detect.py`: the subject and anything worn,
held or ridden, e.g. "cyclist", "person" + "bright yellow motorcycle helmet"; places such as
"the waiting area" are never vetoed) in the answer frame, stored as a 960 px JPEG at index
time and cut into left and right squares. Its lower limit was fitted on the same 33
calibration items as the word test (`retrieval/calibrate_detector.py`), keeping "no limit"
unless a limit does better. Keep rule, fixed beforehand: adopt only if it makes more right
decisions on the 108 labelled queries it was not fitted on and keeps the official 18.

Result (`experiments/stage4_detector/`): **calibration chose no limit**, so the rule and every
answer stay as they are (64/121 both). The detector scores do not separate present from
absent objects at the answer frames: real small objects score lowest (fire hydrant 0.010,
silver drink dispensers 0.012, orange snack packets 0.017, basketball hoop 0.061) while
absent large ones score high (a police car 0.468 on a parking-lot frame, a green garbage
truck 0.160) and a person query scores 0.5-0.6 whatever else it asks for (the skateboard,
the orange safety vest). Any limit that rejects one absent answer loses more real ones.
A higher-resolution or tiled detector run might help the small objects, but it would need
full-resolution frames (about 4 times the 70 MB stored here) and a slower search, and there
was no time to test it on an untouched set. The code stays as an option
(`index --store-frames`, `python -m retrieval.calibrate_detector`), off by default; frames
are no longer stored by default.

### Final run of the submitted system

Rebuilt from scratch with the two submission commands (`python main.py index --videos videos
--out index`, then `search`); the new embeddings are bit-identical to `index_v2` (largest
difference 0.0 for both models). `answers.json` (`experiments/stage4_final/`): **18/24 right
decisions** against 15/24 for the frozen baseline; gained Q05, Q23 and Q24, lost none. Final
measurements (`experiments/stage4_bench/final.json`): 480 frames, build 266.7 s, 7.92 MB, cold
start 15.39 s (median of 15.80 and 14.98 s), warm p50 153.9 ms and p95 267.0 ms over 72 timings.
These were taken after `pip install transformers` upgraded huggingface_hub to 2.8.0, so the
slower cold start than in step 3 (13.58 s) is not attributed to the code.

Detector probe on official queries outside its calibration (`experiments/stage4_detector/probe.json`):
"cyclist" scores 0.042 at Q14's answer (V3 52.5 s) and "bright yellow motorcycle helmet" 0.011
at Q18's (V4 57.0 s), both low as they should be, but the real fire hydrant of Q07 scores 0.010
and the real pedestrian of Q05 0.070, so the probe's own best limit (0.056) would also reject
real answers on the calibration set, where it was not chosen.

### Step 5: a stronger detector on full-HD frames (OWLv2, adopted)

Step 4 failed because OWL-ViT B/32 on 960 px frames could not see small objects. Second
attempt, everything fixed before the runs: frames stored at full HD (1920 px, 214.7 MB for
480 frames); four candidates, OWL-ViT B/32, OWL-ViT B/16 and OWLv2 B/16
(`google/owlv2-base-patch16-ensemble`, Minderer et al. 2023, 960 px input in 16 px patches) on
the two halves of the frame, and OWLv2 on the six 2x3 tiles; each limit fitted on 97 items
(own 20, Q01-Q13 and the reworded sets P-V, which hold many fake answers to learn from); the
candidate with the best calibration balanced accuracy wins (ties: the faster); it is adopted only
if it makes more right decisions on the 44 labelled queries it was not fitted on (Q14-Q24, W, X,
Y; current system 15/44) and keeps the official score at 18 or more.

| Candidate (full-HD frames) | Calibration balanced accuracy | Fake answers vetoed (of 21 the word test lets through) | Real answers lost (of 39) | Seconds per answer |
|---|---|---|---|---|
| OWL-ViT B/32, halves | 0.714 | 1 | 1 (Q07) | 1.3 |
| OWL-ViT B/16, halves | 0.724 | 3 | 1 (Q09) | 6.8 |
| **OWLv2, halves** | **0.783** | **11** | 3 (Q08, R05, T06) | 12.7 |
| OWLv2, tiles | not run to the end | | | about 38 (estimated) |

Deviation from the plan: the tiles run was stopped part way, because at about three times the
cost of the halves (about 38 s per answer on this CPU) it could not be used for search whatever it
scored. OWLv2 is the first detector that sees the small objects: the fire hydrant scores 0.49
(0.010 with B/32 at 960 px) and the camouflage backpack 0.66. Limit chosen: 0.1547.

Test on the 44 queries it was not fitted on (`experiments/stage4_detector2/test_v2_halves/`):
**15 to 20 right decisions**, nothing lost. Vetoed correctly: Q14 (cyclist in the gym), Q18
(yellow motorcycle helmet), W12 (motorbike in the parking lot), W14 (orange traffic cone in the
hallway), Y08 (a person beside the red SUV before the coach arrives). Q19's wrong answer became
`NOT_FOUND` ("exchange" is not an object a detector finds). Official 24: **18 to 19**; the one
loss is Q08 (silver drink dispensers, 0.091 at V3 44.5 s, a calibration item; the reworded T06 asks
for the same object and also fails at 0.085). Adopted, and made the default after weighing its
cost with the author: search is about 80 times slower on this CPU (24 queries in 292 s against
3.5 s), the index stores 215 MB of frames, and transformers plus a 620 MB model are needed.
`main.py search --no-detector` keeps the fast 18/24 mode.

Known weak points: the phrase extraction turns "someone wearing red" into the phrase "red" (R05
lost) and "a person handing ..." into "person handing"; the dispensers are too small and too
unusual for the detector; a GPU would bring the 12 s per answer down to well under a second.

Final run with the detector (`experiments/stage4_final_detector/`, `experiments/stage4_bench/final_detector.json`):
rebuilt with the two submission commands: 245.1 s for the two CLIP indexes plus 14.7 s to
store the 480 full-HD frames, 222.6 MB on disk (214.7 MB of frames); **19/24 right decisions**
(gained over the frozen baseline: Q05, Q14, Q18, Q23, Q24; lost: Q08); cold start 18.84 s
(median of 19.36 and 18.31 s); warm p50 12.20 s, p95 12.96 s, mean 10.39 s over 72 timings
(passes of 251.6, 254.5 and 242.3 s). Answers rejected by the word test skip the detector, which
is why the mean is below the median.

### Step 6: try the next-best frames when the best one fails (tried, not adopted)

Two of the remaining misses are answers rejected at the top frame although the object is in
the clip: Q08 (the dispensers are partly hidden at V3 44.5 s) and Q15 (the top frame is in the
hallway; the right V1 frame ranks 8th). The change: when the best frame fails the word test or
the detector, verify the next-best distinct moments (2 s apart within a video, up to 5 in all)
and answer with the first that passes (`fallback` in the rule, `Searcher.candidate_rows`). A new
untouched set Z (`eval/objects_*`: six static objects reworded, six absent objects including a
red pickup beside the red SUV) was committed before the code (fab7505). Keep rule, fixed
beforehand: more right decisions on Z, and no fewer on official + W + X + Y together (30).

| Setup | **Z (untouched)** | official | W | X | Y |
|---|---|---|---|---|---|
| Current (check the best frame only) | **9/12** | 19 | 6 | 3 | 2 |
| Up to 5 frames | 9/12 | 19 | 6 | 2 | 1 |

Not adopted (`experiments/stage4_fallback/`): Z unchanged, and 2 fewer on the used sets. The
extra chances found fakes rather than the right frames: Q15 was answered at V4 57.0 s (still the
hallway) and Q19 at V4 27.5 s, the wrong-order queries X09 and Y08 were answered, and Q08 stayed
`NOT_FOUND` because the detector missed the dispensers in all five frames. The code stays, off by
default (`fallback` 1). The current system's first untouched record on objects is Z 9/12: the
sign query (Z01) is answered in the wrong room, the lift partly hidden by the bus (Z04) is
rejected, and the red pickup (Z12) is accepted because the red SUV next to the lift looks like one.

**Where this leaves the score.** 19/24. The five misses are: Q08 (an object too small and rare
for the detector), Q15 (CLIP ranks the hallway above the waiting room for "a small sign on a
pole"), and Q12, Q13, Q19 (short actions: reaching, getting up, a hand-over; the right frames rank
4th, 48th and 7th). Each loosening of the checks tried here brought in more fake answers than right
ones, and the actions would need motion between frames or person-level crops, not another check on
a single frame.
