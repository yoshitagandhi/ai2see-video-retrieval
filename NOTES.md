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

Timestamps are `frame_index / fps`, measured from the start of the supplied MP4.
They were checked by decoding the same moments with ffmpeg: our frames at 16.0 s,
36.0 s and 52.5 s of V2 were pixel-identical to ffmpeg's (mean absolute difference
0.00). The contact sheet re-reads every answer frame from the MP4 at
`round(time_s * fps)`.

### Preprocessing

CLIP's default preprocessing resizes the short side to 224 px and centre-crops,
which throws away the left and right 22% of a 16:9 frame. Frames are therefore
**letterboxed**: scaled to fit inside 224 x 224 and padded with CLIP's mean colour,
which becomes exactly zero after normalisation. `docs/what_clip_sees.png` shows the
result. The Q03 answer (V2 30.5 s) has the cyclist in the leftmost part of the frame,
inside the area a centre crop would remove. Measuring Q03 with centre cropping is a
planned ablation, not yet run.

### Run record (final Checkpoint 1 index and search)

| Item | Value |
|---|---|
| Model | open_clip `ViT-B-32-quickgelu`, weights tag `openai` |
| Weight identifier | Hugging Face `timm/vit_base_patch32_clip_224.openai` |
| Libraries | open_clip 4.3.0, torch 2.16.0+cpu, opencv-python-headless 5.1.0.95 |
| Device | CPU (HP Pavilion laptop, AMD Ryzen 5, 16 GB RAM, no CUDA GPU) |
| Videos | V1, V2: 60 s each, 1920x1080, 30 fps |
| Frames processed | 240 (120 per video, 2 fps) |
| Embeddings | 240 x 512, float32 |
| Index size | 505,138 bytes (`embeddings.npy` 491,648 + `frames.json` 13,490) |
| Indexing time | 17.6 s (CLIP encoding 12.6 s, decoding and letterboxing 5.0 s), plus 2.1 s model load |
| Warm query latency | median 44.9 ms per query (mean 45.7, max 47.6, 5 queries) |

Warm query latency is measured after one warm-up query and covers text encoding,
similarity against all 240 frames and ranking. Model loading (about 2.5 s) is
excluded. CLIP is about 70% of indexing time, so encoding is the part to optimise.
Timings vary between runs: an earlier identical index run took 22.3 s while the
laptop was busier.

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
