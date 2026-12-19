# Changelog

Changes after each checkpoint are recorded here, newest first.

## Stage 4 (2026-12-19)

- Option, not default: `fallback` in the rule verifies up to N distinct next-best moments when the best
  frame fails. With 5: untouched set Z 9/12 both, used sets 30 to 28; not adopted. Object set
  `eval/objects_*` (Z) added.
- Default: OWLv2 object check (`google/owlv2-base-patch16-ensemble`) on full-HD frames stored by
  `main.py index` (`--no-frames` to skip), limit 0.1547 fitted on 97 items. Official 18 to 19
  (Q14, Q18 now NOT_FOUND; Q08 lost); 44 queries it was not fitted on 15 to 20. About 12 s per
  answer on CPU; `search --no-detector` keeps the fast mode. transformers is now a requirement.
  `calibrate_detector --detector-model --crops --extra-sets`, `frames_store --width`.
- Option, not default: an OWL-ViT object detector as a second check (`retrieval/detect.py`,
  `retrieval/calibrate_detector.py`, `index --store-frames`, `retrieval/frames_store.py`). Calibration
  chose no limit (small real objects score below large absent ones), so no answer changes; not adopted.
  transformers is only needed for this option (`requirements-detector.txt`).
- Text is encoded over only the token positions the batch needs instead of all 77 (exact: CLIP's text
  transformer is causal and reads the end-of-text token; checked against open_clip at first use).
  Warm p50 417 to 147 ms, p95 804 to 266 ms per query; cold start 12.25 to 13.58 s; every answer on
  all 121 labelled queries unchanged. `--full-text-pass` keeps the old pass. `retrieval/benchmark.py`
  measures frames, build time, disk size, cold start and warm p50/p95 as Stage 4 asks.
- Event order chooses the video by how much the condition rises within it (smoothed peak minus
  median), not by its highest score, so a scene that always looks like the condition does not
  win (`--order-condition contrast`, default; `peak` is step 1). Official 24: 17 to 18 (Q24);
  untouched set Y: 1/9 both. Second order set `eval/order2_*` (Y) added.
- Event order (`retrieval/order.py`, on by default, `--no-order` to switch off): "X after Y",
  "X, before Y", "After Y, X", once/until. The main event is searched only on the asked-for
  side of the condition event, found as a run of frames per video; the word test checks the
  main event's words. Official 24: 15 to 17 right decisions (Q05, Q23); untouched order set
  X: 1/10 to 3/10. Time words ("again", "still", "then", "now", "already") are ignored by
  the word test. `run_sets --only` and `--no-order` added.
- Q21 to Q24 labelled; `queries.json` holds all 24 public queries; frozen baseline in
  `experiments/stage4_baseline/` (15/24).

## After checkpoint 3 (2026-12-19)

- `calibrate --extra-sets` adds whole labelled sets to calibration. Refitting the rule on 97
  items (with the six used reworded sets) did not change any answer on the untouched seventh
  set W (4/14 both) and lost one official query; not adopted. Seventh reworded set
  `eval/paraphrase7_*` added. Untouched-set record of the current system: 36/68.
- Option, not default: `calibrate --fuse W` ranks frames with a weighted sum of both models'
  standardised scores. Equal weights: 1/12 on the untouched sixth set V against 3/12 for the
  current system, 42/84 against 51/84 overall; not adopted. Sixth reworded set
  `eval/paraphrase6_*` added.
- Options, not default: `--prompt-mode ensemble` (five camera-style prompt templates
  averaged) and `calibrate --object-check` (lower limit on how much the object alone stands
  out at the chosen frame). Neither passed its keep rule on the untouched fifth reworded set
  (current 11/12; templates 8/12; object check 10/12; both 10/12, though 15/20 on the
  official queries). `retrieval/run_sets.py` scores one setup on every labelled set
  (`eval/test_sets.json`). Rule files now create their folder.
- Tried ViT-L/14 as the ranking model: better on the untouched fourth reworded set (5/10
  against 3/10) but 15 right decisions worse over the other 50 queries and about 4 times
  slower to index; not adopted. Fourth reworded set `eval/paraphrase4_*` added.
- Word test averaged over the chosen frame and one sampled frame on each side (`neighbours`
  in the rule, `--neighbours` in calibrate, default 1). Default rule now `words=target`,
  `neighbours=1`, `min_support < -0.01258`. Untouched third reworded set 8/10 (was 7/10);
  official 20 unchanged at 13/20 (Q17 gained, Q18 lost).
- `retrieval/score_curve.py` dumps per-frame scores for chosen queries (diagnosis).
- The word test can use only the target phrase (`words` in the rule; `--words` in
  calibrate, default compares both). Default rule now `words=target`,
  `min_support < -0.01109`. Official 20 unchanged (13/20); first reworded set 6/10 (was 5/10);
  second, untouched reworded set 7/10 (unchanged).
- Two models by default. `main.py index` builds a CLIP ViT-B/16 index of full frames (ranks
  frames) and a ViT-B/32 index with 2x3 tiles in `OUT/evidence` (checks the query words for
  NOT_FOUND); `main.py search` uses `--pooling full` and the evidence index automatically.
  13/20 right decisions against 11/20 for checkpoint 3; ranking hit@1 12/16 against 9/16;
  warm query p50 43.3 ms against 68.9 ms; indexing 255 s against 178 s. A clean rebuild with
  the default commands reproduced the rule and the answers byte for byte.
- Rule recalibrated for the two-model setup: `min_support < -0.01187` (calibration 0.785).
- New flags: `--evidence-model`, `--evidence-tiles`, `--no-evidence` (index);
  `--evidence-index`, `--evidence-pooling`, `--no-evidence` (search, calibrate). A run refuses
  two indexes whose frames differ. Test for the two-model word check (23 tests).
- Experimental `--route` for search and calibrate: a query that names a place is searched
  inside the clip that best matches the place phrase, and rejected when its target is
  clearly stronger elsewhere. 11/20 like checkpoint 3 (fixes Q05, Q14; loses Q16, Q18), so it
  is off by default. Idea credited to another candidate's Stage 3; code our own.
- Words in "after/before/until/once" clauses are no longer required by the evidence test.
  Default answers unchanged.
- Two tests for place splitting, time clauses and routing (22 tests).

## Checkpoint 3 (2026-12-19)

- NOT_FOUND answers: `retrieval/rejection.py` measures leave-one-word-out evidence at the
  best frame; `main.py search` answers `{"id", "status": "NOT_FOUND"}` when the weakest
  content word has support below the calibrated threshold (`retrieval/rejection_rule.json`,
  `min_support < -0.01408`). `--no-reject` restores the checkpoint 2 behaviour.
- `retrieval/calibrate.py` chooses the signal and threshold on a calibration set (20 author
  queries in `eval/calibration_queries.json` plus Q01 to Q13); Q14 to Q20 are held out.
- `retrieval/check_answers.py` scores answers files including NOT_FOUND (correct, wrong
  place, missed, false match, correct rejection) and lists the changes between two runs.
- Labels for Q14 to Q20 (four absent); `evaluate.py` skips absent queries.
- Results: 11/20 right decisions against 9/20 for the frozen baseline; held-out Q14 to Q20
  4/7 against 1/7. Q16, Q18, Q20 rejected; Q05 lost; Q14 still a false match.
- First calibration (author queries only) rejected; results kept in
  `experiments/stage3_rejection/v1_own_set_only/`. Tests for the rule, the threshold choice
  and answer grouping (20 tests).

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
