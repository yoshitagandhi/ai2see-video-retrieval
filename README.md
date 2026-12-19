# Semantic video retrieval with CLIP (AI2SEE assessment)

Find a moment in a collection of silent videos by describing it in plain English.
Each video is indexed once: frames are sampled, encoded with OpenAI's CLIP
(ViT-B/32) and saved to disk. A query is encoded with the same model and the
single most similar frame across all videos is returned with its video ID and
timestamp.

Each frame is also encoded as six overlapping magnified tiles, so small details get
more of CLIP's 224 px input. A frame's score is the mean of its full-frame score for the
whole query and its best tile score for the query's target phrase (the words before
"on", "near", "behind" and similar).

When the best frame contradicts a word of the query (removing that word raises the
score), the answer is `NOT_FOUND` instead. The threshold was calibrated on separate
queries (`retrieval/calibrate.py`).

Results on the supplied clips (four videos, 20 queries, four of them about things that are
not there, scored against hand-labelled windows in `eval/ground_truth.json`): 11 of 20
right decisions (8 correct frames, 3 correct NOT_FOUND) against 9 of 20 for the
checkpoint 2 system, and 4 of 7 against 1 of 7 on the held-out Stage 3 queries.
Measurements, before/after evidence, a rejected first calibration and the remaining
failures are in `NOTES.md`.

![Contact sheet](contact_sheet.jpg)

## Setup

Tested on Windows, Python 3.11, CPU only.

```
conda create -n ai2see python=3.11 -y
conda activate ai2see
pip install -r requirements.txt
```

The first run downloads the CLIP weights (605 MB) from Hugging Face
(`timm/vit_base_patch32_clip_224.openai`, revision
`a6f597a30f7b82c51704746581f9a4e41421e878`) into the local cache. The index manifest
records that revision and the file's SHA-256, and search warns if the weights loaded
later differ. A GPU is used automatically when PyTorch can see one; otherwise
everything runs on the CPU.

## Usage

Run from the repository root. Video files are named by video ID (`V1.mp4` -> `V1`).

```
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Optional flags:

| Command | Flag | Default | Meaning |
|---|---|---|---|
| index | `--fps` | 2.0 | frames sampled per second of video |
| index | `--batch-size` | 16 | frames per CLIP forward pass |
| index | `--model` / `--pretrained` | `ViT-B-32-quickgelu` / `openai` | open_clip model and weights |
| index | `--device` | auto | `cpu` or `cuda` |
| index | `--resize-mode` | `letterbox` | how frames are made square: `letterbox`, `squash` or `crop` |
| index | `--tiles` | `2x3` | extra overlapping square tiles per frame (rows x columns), or `none` |
| search | `--prompt-mode` | `caption` | `raw` sends the query as written; `caption` drops a leading "Find/Show" and prefixes "a photo of" |
| search | `--details` | none | JSON with the top-5 frames per query, weights check and warm query latency |
| search | `--latency-rounds` | 5 | times each query is re-run for the p50/p95 latency |
| search | `--pooling` | `focus` | how a frame's view scores become one score: `full` (full frame only), `max` (best view), `mix` (mean of full frame and best tile) or `focus` (like `mix`, but tiles are scored against the query's target phrase) |

| search | `--reject-rule` | `retrieval/rejection_rule.json` | calibrated NOT_FOUND rule |
| search | `--no-reject` | off | always answer FOUND, as in checkpoints 1 and 2 |
| search | `--route` | off | experimental place routing; needs a rule calibrated with `python -m retrieval.calibrate --route` (see NOTES.md) |

The search command always uses the model recorded in the index manifest, so
queries and frames are encoded by the same model.

Contact sheet, evaluation against the labelled windows, and tests:

```
python -m retrieval.contact_sheet --videos videos --answers answers.json --queries queries.json --out contact_sheet.jpg
python -m retrieval.evaluate --index index --queries queries.json --prompt-mode raw caption
python -m retrieval.calibrate --index index --extra-ids Q01-Q13 --report calibration.json
python -m retrieval.check_answers --answers baseline=experiments/stage3_baseline/answers.json final=answers.json
python -m pytest -q tests
```

`retrieval/evaluate.py` accepts several index folders, prompt modes and pooling rules in
one run; `--sheet-query Q06 --videos videos` also draws that query's top five frames for
every setting, to compare the same evidence before and after a change.

`--tiles none --pooling full` reproduces the Checkpoint 1 baseline. Tiles make indexing
about 4.7x slower (176 s instead of 38 s for four one-minute clips on a laptop CPU), and
`focus` pooling raises warm query latency from about 44 ms to about 69 ms (p50), because
each query is encoded with and without its context.

## Output format

`answers.json` is a JSON array with exactly one item per query, in input order:

```
[{"id": "Q02", "status": "FOUND", "video_id": "V2", "time_s": 19.0, "score": 0.3455},
 {"id": "Q16", "status": "NOT_FOUND"}]
```

- `NOT_FOUND` items carry only `id` and `status`.
- `time_s` is seconds from the start of that video file, read from the decoder clock.
- `score` is the cosine similarity between the query's CLIP text embedding and the
  frame's CLIP image embedding. It ranges from -1 to 1, higher is a better match,
  and it is a ranking score only: it is not a probability, and values from
  different models cannot be compared. In the checkpoint runs the winning scores were 0.17 to 0.37.

## How it works

1. **Sampling** (`retrieval/video.py`): every frame is read in order and the first
   frame of each 0.5 s slot is kept (2 fps). Timestamps come from the decoder clock,
   so variable frame rate files are handled; `frame_index / fps` is kept as a cross-check.
2. **Preprocessing and encoding** (`retrieval/encoder.py`): each frame is letterboxed
   into a square (padded with CLIP's mean colour) so the whole 16:9 frame is seen, and
   cut into six overlapping 720 px tiles (2 x 3); all seven views are encoded with CLIP.
   Embeddings are L2-normalised.
3. **Index** (`retrieval/index_store.py`): `embeddings.npy` (N frames x 7 views x 512 float32),
   `frames.json` (video ID, frame index and time for each row) and `manifest.json`
   (model identifiers, sampling settings, timings, index size).
4. **Search** (`retrieval/search.py`): queries are encoded in one batch, scored against
   every view of every frame, the view scores are pooled into one score per frame, and the
   highest-scoring frame wins.
5. **Rejection** (`retrieval/rejection.py`): each content word is removed in turn and the
   best frame re-scored; if removing a word raises the score by more than the calibrated
   0.014, the frame contradicts the query and the answer is `NOT_FOUND`.
6. **Contact sheet** (`retrieval/contact_sheet.py`): re-reads each answer's frame from
   the video on the same clock, which also checks the timestamp.
7. **Evaluation** (`retrieval/evaluate.py`, `retrieval/check_answers.py`,
   `eval/ground_truth.json`): hit@1, hit@5, MRR and margins for ranking; correct, wrong
   place, missed, false match and correct NOT_FOUND for answers files. Never used by `main.py`.

## Repository layout

```
main.py                     CLI: index and search
retrieval/                  sampling, encoder, index storage, search, contact sheet
eval/ground_truth.json      hand-labelled windows used only for evaluation (empty = absent)
eval/calibration_queries.json  author-written present/absent queries for calibration
retrieval/rejection_rule.json  the calibrated NOT_FOUND rule loaded by search
tests/test_pipeline.py      fast tests with synthetic videos and a fake encoder
answers.json                answers for queries.json (Q01 to Q20) with the current defaults
search_details.json         top-5 frames per query and warm query latency
contact_sheet.jpg           best frame per query
experiments/                outputs of the experiments described in NOTES.md
experiments/stage2_baseline frozen Checkpoint 1 code on four videos, before any Stage 2 change
experiments/stage2_tiles    tiled index: evaluation, Q06 evidence sheet and probes
experiments/stage3_baseline frozen checkpoint 2 code on 20 queries, before any Stage 3 change
experiments/stage3_rejection calibration, answers, comparison and contact sheet (v1_own_set_only: rejected first attempt)
docs/what_clip_sees.png     frames after letterboxing, as CLIP receives them
NOTES.md  AGENT_LOG.md  CHANGELOG.md
```

The original videos and the generated `index/` folder are not committed.

## Credits

- Video: MEVA (Multiview Extended Video with Activities), Kitware Inc. and IARPA,
  CC BY 4.0. Frames in `contact_sheet.jpg` and `docs/` come from these clips; see `CREDIT.txt`.
- Model: CLIP, Radford et al., "Learning Transferable Visual Models From Natural
  Language Supervision", 2021, OpenAI weights loaded through
  [open_clip](https://github.com/mlfoundations/open_clip).
- No third-party code was copied. The code was written with an AI coding assistant
  and checked as described in `AGENT_LOG.md`.
