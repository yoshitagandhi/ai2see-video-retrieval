# Semantic video retrieval with CLIP (AI2SEE assessment)

Find a moment in a collection of silent videos by describing it in plain English.
Each video is indexed once: frames are sampled, encoded with OpenAI's CLIP and saved
to disk. A query is encoded with the same models and the single most similar frame
across all videos is returned with its video ID and timestamp, or `NOT_FOUND` when the
frame contradicts the query.

Two CLIP models share the work. ViT-B/16 encodes each whole frame and picks the best
frame for a query. ViT-B/32 encodes each frame plus six overlapping magnified tiles and
checks the query's words at that frame: if removing one word makes the frame match
better, the frame contradicts the query and the answer is `NOT_FOUND`.

The rejection threshold was calibrated on separate queries (`retrieval/calibrate.py`).
Queries that name two moments ("X after Y", "Before Y, show X") are answered by an
event-order step (`retrieval/order.py`): the main event is searched only on the asked-for side
of the condition event, in the video where the condition clearly happens.

A third check uses the OWLv2 open-vocabulary detector: if it cannot find the query's object
(the subject and anything worn, held or ridden) in the full-HD answer frame, the answer is
`NOT_FOUND`. It catches absent objects in matching scenes (a cyclist in the gym, a yellow helmet
in the hallway) that CLIP's word test lets through.

Results on the supplied clips (four videos, 24 public queries, four of them about things that
are not there, scored against hand-labelled windows in `eval/ground_truth.json`): **19 of 24
right decisions** (15 correct frames, 4 correct NOT_FOUND), against 15 of 24 for the frozen
Stage 3 system; on the 44 labelled queries not used to fit the detector, 20 against 15 without
it. The Stage 4 report is `REPORT.md`; measurements, before/after evidence,
rejected attempts and the remaining failures are in `NOTES.md`. On six sets of reworded
queries, each untouched when first run, it makes 36 of 68 right decisions
(`eval/paraphrase2_*` to `eval/paraphrase7_*`): 20 of 35 real queries are answered at a
labelled moment, and 16 of 33 absent queries are rejected; on two untouched event-order sets
(`eval/order_*`, `eval/order2_*`) it makes 4 of 19. Rejection is the weak part on
new wording: it works when the query names something the frame contradicts (often a colour),
not when an absent object sits in a scene that otherwise matches.
`python -m retrieval.run_sets --index index --rule retrieval/rejection_rule.json --out-dir run`
scores the current setup on every labelled set.

![Contact sheet](contact_sheet.jpg)

## Setup

Tested on Windows, Python 3.11, CPU only.

```
conda create -n ai2see python=3.11 -y
conda activate ai2see
pip install -r requirements.txt
```

The detector (`google/owlv2-base-patch16-ensemble`, about 620 MB; the revision used is recorded
in `experiments/stage4_final_detector/owlv2_revision.txt`) is downloaded the same way on the
first search.

The first run downloads two sets of CLIP weights from Hugging Face into the local cache:
ViT-B/16 (599 MB, `timm/vit_base_patch16_clip_224.openai`, revision
`977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d`) and ViT-B/32 (605 MB,
`timm/vit_base_patch32_clip_224.openai`, revision
`a6f597a30f7b82c51704746581f9a4e41421e878`). Each index manifest records its revision and
the file's SHA-256, and search warns if the weights loaded later differ. A GPU is used automatically when PyTorch can see one; otherwise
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
| index | `--model` / `--pretrained` | `ViT-B-16-quickgelu` / `openai` | open_clip model that ranks frames, and its weights |
| index | `--device` | auto | `cpu` or `cuda` |
| index | `--resize-mode` | `letterbox` | how frames are made square: `letterbox`, `squash` or `crop` |
| index | `--tiles` | `none` | extra overlapping square tiles per frame for the ranking model (rows x columns) |
| index | `--evidence-model` / `--evidence-tiles` | `ViT-B-32-quickgelu` / `2x3` | model and tiles of the evidence index saved in `OUT/evidence` |
| index | `--no-evidence` | off | build only the ranking index |
| search | `--prompt-mode` | `caption` | `raw` sends the query as written; `caption` drops a leading "Find/Show" and prefixes "a photo of" |
| search | `--details` | none | JSON with the top-5 frames per query, weights check and warm query latency |
| search | `--latency-rounds` | 5 | times each query is re-run for the p50/p95 latency |
| search | `--pooling` | `full` | how a frame's view scores become one score: `full` (full frame only), `max` (best view), `mix` (mean of full frame and best tile) or `focus` (like `mix`, but tiles are scored against the query's target phrase) |

| search | `--reject-rule` | `retrieval/rejection_rule.json` | calibrated NOT_FOUND rule |
| search | `--evidence-index` / `--evidence-pooling` | `INDEX/evidence` / `focus` | index and pooling whose model checks the query words |
| search | `--no-evidence` | off | check the words with the ranking model itself |
| search | `--no-reject` | off | always answer FOUND, as in checkpoints 1 and 2 |
| search | `--prompt-mode ensemble` | off | average five camera-style prompt templates (tried, not adopted; see NOTES.md) |
| search | `--route` | off | experimental place routing; needs a rule calibrated with `python -m retrieval.calibrate --route` (see NOTES.md) |
| search | `--no-order` | off | treat "X after Y" as one description, as in Stages 1 to 3 |
| search | `--order-condition` | `contrast` | how the condition event rates a video: its rise within the video, or `peak` (its best score) |
| search | `--full-text-pass` | off | encode text over all 77 token positions (the slower Stage 3 pass; same results) |
| index | `--no-frames` | off | do not store the full-HD JPEG frames the detector reads (search then skips the detector) |
| index | `--frame-width` | 1920 | width of the stored frames |
| search | `--no-detector` | off | skip the OWLv2 check: about 80 times faster on CPU, 18/24 instead of 19/24 here |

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

Earlier setups stay reproducible: `--model ViT-B-32-quickgelu --tiles none --no-evidence`
with `search --pooling full --no-reject` is the Checkpoint 1 baseline, and
`--model ViT-B-32-quickgelu --tiles 2x3 --no-evidence` with `search --pooling focus
--no-evidence` and the checkpoint 3 rule (`experiments/stage3_rejection/rejection_rule.json`)
is checkpoint 3.

Cost on a laptop CPU for four one-minute clips (`python -m retrieval.benchmark --index index
--queries queries.json --out bench.json`, fresh build of the submitted system): 480 frames,
indexing 260 s (ViT-B/16 94 s, ViT-B/32 with tiles 151 s, full-HD frames 15 s), 223 MB on disk
(215 MB of it frames), cold start to the first answer 18.8 s, warm 12.2 s (p50) and 13.0 s (p95)
per query. Almost all of that is the OWLv2 check on CPU, about 12 s for each answer the word
test accepts (a GPU would cut it to well under a second). Without the detector (`--no-detector`): cold start 15.4 s, warm 154 ms (p50) and
267 ms (p95). Text is encoded over only the token positions it uses, which cut warm latency from
417 to 147 ms (p50) in a back-to-back comparison with identical answers; see `REPORT.md`.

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
   into a square (padded with CLIP's mean colour) so the whole 16:9 frame is seen. ViT-B/16
   encodes the whole frame; ViT-B/32 encodes it plus six overlapping 720 px tiles (2 x 3).
   Embeddings are L2-normalised.
3. **Index** (`retrieval/index_store.py`): per model, `embeddings.npy` (N frames x views x
   512 float32), `frames.json` (video ID, frame index and time for each row) and
   `manifest.json` (model identifiers, weights fingerprint, sampling settings, timings,
   index size). The ViT-B/32 index sits in `evidence/` inside the main index.
4. **Search** (`retrieval/search.py`): queries are encoded in one batch, scored against
   every frame with ViT-B/16, and the highest-scoring frame wins. Text is encoded over only the
   token positions it uses (`retrieval/encoder.py`, checked against the full pass at first use).
   A query with "after/before/once/until" goes through `retrieval/order.py`: the condition
   event's run of frames is found in each video, and the main event is taken from the asked-for
   side of it.
5. **Rejection** (`retrieval/rejection.py`): at that frame, ViT-B/32 scores the query with
   each word of its target phrase removed in turn (scenery after "on/near/beside" and words
   in an "after/before" clause are skipped), averaged over the frame and its neighbours
   0.5 s either side; if removing a word raises the score by more than the calibrated 0.013,
   the frame contradicts the query and the answer is `NOT_FOUND`.
6. **Object check** (`retrieval/detect.py`): when the word test accepts an answer, OWLv2 looks for
   the query's object phrases in the two full-HD halves of the stored frame (`INDEX/frames/`); if
   the weakest phrase's best box scores below 0.155, the answer is `NOT_FOUND`.
7. **Contact sheet** (`retrieval/contact_sheet.py`): re-reads each answer's frame from
   the video on the same clock, which also checks the timestamp.
8. **Evaluation** (`retrieval/evaluate.py`, `retrieval/check_answers.py`,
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
answers.json                answers for queries.json (Q01 to Q24) with the current defaults
REPORT.md                   Stage 4 report: results, measurements, failure analyses
retrieval/benchmark.py      Stage 4 measurements: frames, build time, disk, cold start, warm p50/p95
search_details.json         top-5 frames, event-order choices and word-test evidence per query
contact_sheet.jpg           best frame per query
experiments/                outputs of the experiments described in NOTES.md
experiments/stage2_baseline frozen Checkpoint 1 code on four videos, before any Stage 2 change
experiments/stage2_tiles    tiled index: evaluation, Q06 evidence sheet and probes
experiments/stage3_baseline frozen checkpoint 2 code on 20 queries, before any Stage 3 change
experiments/stage3_rejection calibration, answers, comparison and contact sheet (v1_own_set_only: rejected first attempt)
experiments/stage3_routing  place routing experiment (not adopted)
experiments/model_b16       ViT-B/16 ranking evaluation and the two-model trials
experiments/stage3_two_models  the default two-model run: calibration, answers, comparison
experiments/stage4_baseline frozen Stage 3 system on all 24 public queries, before any Stage 4 change
experiments/stage4_*        event order, video choice, speed measurements, detector trials, final runs
docs/what_clip_sees.png     frames after letterboxing, as CLIP receives them
NOTES.md  AGENT_LOG.md  CHANGELOG.md
```

The original videos and the generated index folders are not committed.

## Credits

- Video: MEVA (Multiview Extended Video with Activities), Kitware Inc. and IARPA,
  CC BY 4.0. Frames in `contact_sheet.jpg` and `docs/` come from these clips; see `CREDIT.txt`.
- Model: CLIP, Radford et al., "Learning Transferable Visual Models From Natural
  Language Supervision", 2021, OpenAI weights loaded through
  [open_clip](https://github.com/mlfoundations/open_clip).
- Detector: OWLv2, Minderer et al., "Scaling Open-Vocabulary Object Detection", 2023
  (`google/owlv2-base-patch16-ensemble`), and OWL-ViT, Minderer et al. 2022 (tried), through
  Hugging Face transformers.
- No third-party code was copied. The code was written with an AI coding assistant
  and checked as described in `AGENT_LOG.md`.
