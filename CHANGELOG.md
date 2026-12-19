# Changelog

Changes after each checkpoint are recorded here, newest first.

## After checkpoint 2 (2026-12-19)

- `--pooling focus` (new default): tiles are scored against the query's target phrase, the
  full frame against the whole query. 8/13 top-1 and MRR 0.625 against 7/13 and 0.616 for
  `mix`; Q08 and Q13 regress (see NOTES.md). Search-time only, no re-indexing. The two
  phrases are encoded in one batch: warm latency p50 69.4 ms (91.0 ms when encoded separately).
- Credit: a similar idea (local crops scored mainly against a subject phrase) appears in
  another candidate's public repository, github.com/usaidm291/-semantic-video-retrieval;
  read after our checkpoint 2 commit, no code copied.
- 17 tests.

## Checkpoint 2 (2026-12-19)

- V3 and V4 added; `queries.json` now holds Q01 to Q13; labelled windows for Q06 to Q13.
- Frozen baseline (tag `stage2-frozen-baseline`) run on four videos before any change;
  results in `experiments/stage2_baseline/`. Q06 inspected and a prediction committed
  before the change.
- Tiled views: `--tiles` (default `2x3`) stores the full frame plus six overlapping 720 px
  tiles per frame; `--pooling full|max|mix` (default `mix`) at search time. Index embeddings
  are now (frames, views, dim); older single-view indexes still load.
- `retrieval/evaluate.py`: `--pooling`, top-5 frames per query with the deciding view, and
  `--sheet-query` for before/after evidence sheets.
- Q06 labels tightened to the times the backpack is visible.
- Tests for tile coverage, pooling, old indexes and the small-object failure (15 tests).

## After checkpoint 1 (2026-12-19)

- Timestamps now come from the decoder clock (OpenCV FFmpeg backend) with `frame_index / fps`
  as a cross-check; the manifest records the clock and the largest difference per video.
  Answers on V1 and V2 are unchanged (difference 0.0 s). New test with a variable frame rate clip.
- Contact sheet finds frames on the same clock instead of `round(time_s * fps)`.
- Index manifest records the weights' Hugging Face revision, file size and SHA-256;
  search compares the revision and reports `weights_check`.
- Warm latency reported as p50/p95 over 25 runs plus batch throughput.
- `--resize-mode letterbox|squash|crop` and `retrieval/evaluate.py` with labelled windows in
  `eval/ground_truth.json`; resize-mode comparison in NOTES.md. Default stays letterbox.
- Evaluation exits with a clear error for a missing index. 12 tests.

## Checkpoint 1 (2026-12-19)

- Baseline semantic video retrieval: uniform 2 fps sampling with frame-index timestamps,
  letterboxed frames encoded with OpenAI CLIP ViT-B/32 (`ViT-B-32-quickgelu`, `openai`),
  index saved as `embeddings.npy`, `frames.json` and `manifest.json`.
- `main.py index` and `main.py search` commands; answers in the required JSON format.
- Default prompt mode `caption` (drops a leading "Find"/"Show", prefixes "a photo of").
- Contact sheet script, pytest suite (9 tests), notes, agent log.
