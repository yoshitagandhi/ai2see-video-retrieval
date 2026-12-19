# Changelog

Changes after each checkpoint are recorded here, newest first.

## Checkpoint 1 (2026-12-19)

- Baseline semantic video retrieval: uniform 2 fps sampling with frame-index timestamps,
  letterboxed frames encoded with OpenAI CLIP ViT-B/32 (`ViT-B-32-quickgelu`, `openai`),
  index saved as `embeddings.npy`, `frames.json` and `manifest.json`.
- `main.py index` and `main.py search` commands; answers in the required JSON format.
- Default prompt mode `caption` (drops a leading "Find"/"Show", prefixes "a photo of").
- Contact sheet script, pytest suite (9 tests), notes, agent log.
