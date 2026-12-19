# Semantic video retrieval with CLIP (AI2SEE assessment)

Find a moment in a collection of silent videos by describing it in plain English.
Each video is indexed once: frames are sampled, encoded with OpenAI's CLIP
(ViT-B/32) and saved to disk. A query is encoded with the same model and the
single most similar frame across all videos is returned with its video ID and
timestamp.

Checkpoint 1 result on the supplied clips: 5 of 5 queries land on a frame where
the requested evidence is visible (checked by eye, see `contact_sheet.jpg`).
Details, measurements and the analysis of a weak result are in `NOTES.md`.

![Contact sheet](contact_sheet.jpg)

## Setup

Tested on Windows, Python 3.11, CPU only.

```
conda create -n ai2see python=3.11 -y
conda activate ai2see
pip install -r requirements.txt
```

The first run downloads the CLIP weights (about 350 MB) from Hugging Face
(`timm/vit_base_patch32_clip_224.openai`) into the local cache. A GPU is used
automatically when PyTorch can see one; otherwise everything runs on the CPU.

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
| search | `--prompt-mode` | `caption` | `raw` sends the query as written; `caption` drops a leading "Find/Show" and prefixes "a photo of" |
| search | `--details` | none | JSON with the top-5 frames per query and warm query latency |

The search command always uses the model recorded in the index manifest, so
queries and frames are encoded by the same model.

Contact sheet and tests:

```
python -m retrieval.contact_sheet --videos videos --answers answers.json --queries queries.json --out contact_sheet.jpg
python -m pytest -q tests
```

## Output format

`answers.json` is a JSON array with exactly one item per query, in input order:

```
[{"id": "Q01", "status": "FOUND", "video_id": "V1", "time_s": 14.5, "score": 0.2615}]
```

- `time_s` is seconds from the start of that video file, computed as frame index / frame rate.
- `score` is the cosine similarity between the query's CLIP text embedding and the
  frame's CLIP image embedding. It ranges from -1 to 1, higher is a better match,
  and it is a ranking score only: it is not a probability, and values from
  different models cannot be compared. In the checkpoint runs the winning scores were 0.17 to 0.37.

## How it works

1. **Sampling** (`retrieval/video.py`): every frame is read in order and the first
   frame of each 0.5 s slot is kept (2 fps). Timestamps come from the frame index,
   so they never drift.
2. **Preprocessing and encoding** (`retrieval/encoder.py`): each frame is letterboxed
   into a square (padded with CLIP's mean colour) so the whole 16:9 frame is seen,
   then encoded with CLIP. Embeddings are L2-normalised.
3. **Index** (`retrieval/index_store.py`): `embeddings.npy` (N x 512 float32),
   `frames.json` (video ID, frame index and time for each row) and `manifest.json`
   (model identifiers, sampling settings, timings, index size).
4. **Search** (`retrieval/search.py`): queries are encoded in one batch, scored against
   every frame with a matrix product, and the highest-scoring frame wins.
5. **Contact sheet** (`retrieval/contact_sheet.py`): re-reads each answer's frame from
   the MP4 at `round(time_s * fps)`, which also checks the timestamp.

## Repository layout

```
main.py                     CLI: index and search
retrieval/                  sampling, encoder, index storage, search, contact sheet
tests/test_pipeline.py      fast tests with a synthetic video and a fake encoder
answers.json                checkpoint answers for queries.json
search_details.json         top-5 frames per query and warm query latency
contact_sheet.jpg           best frame per query
experiments/                outputs of the experiments described in NOTES.md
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
