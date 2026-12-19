# Stage 4 report: event order and speed

**System.** `main.py index` samples 2 frames/s into two CLIP indexes: ViT-B/16 full frames rank,
ViT-B/32 (full frame plus six magnified tiles) checks the query's words at the chosen frame.
`main.py search` picks the best frame, handles "X after/before Y" with an event-order step, and
answers `NOT_FOUND` when leaving out one of the query's object words makes the frame match better
(threshold calibrated on separate queries). Same two commands; MP4s stay outside the repository.

## Results

Right decisions against `eval/ground_truth.json` (correct frame in a labelled window, or
`NOT_FOUND` for an absent object). Each change had a keep rule written before its run and a test
set committed before first use.

| Step | Official 24 | Untouched test set (first run) |
|---|---|---|
| Frozen baseline (Stage 3 system, 0c22ed4) | 15 | order set X: 1/10 |
| 1. Event order (`retrieval/order.py`) | 17 | **X: 3/10** |
| 2. Video chosen by the condition's rise within it | **18** | order set Y: 1/9 (1/9 before) |
| 3. Trimmed text pass (speed) | 18 | all 121 labelled answers identical |
| 4. OWL-ViT object detector check | 18 | not adopted: calibration kept no limit |

Final: Q01-Q11, Q17, Q21-Q24 correct, Q16 and Q20 correctly `NOT_FOUND`; Q12, Q13, Q19 at the
wrong moment; Q15 wrongly rejected; Q14, Q18 answered although absent. Unseen wording is harder:
36/68 on six reworded sets and 4/19 on the two order sets, untouched when first run. Event order
works when CLIP already ranks the main event well; new wording mostly fails on ranking and
rejection, not on the order logic.

**Event order.** The query is split into the event to show and the condition ("Show the bus ...,
before the cyclist appears"). In each video the condition's run is the stretch around its best
frame that stays above halfway between the video's median and peak. Arrival verbs use the run's
start, leaving verbs ("are gone") its end, other actions its end for "after" and start for
"before". Only frames on the asked-for side can answer, in the video with the best main-event
score plus the condition's rise within that video.

## Bottleneck, improvement and measurements

Repeated search is dominated by text encoding: the word test re-encodes each query with every
object word left out (5-10 texts). open_clip runs the text transformer over 77 token positions;
our texts use 10-30. The transformer is causal and the embedding is read at the end-of-text token,
so running only the positions the batch needs gives the same result. The encoder checks this
against open_clip at first use (difference 0.0 on both models) and falls back otherwise.

Same laptop (AMD Ryzen, 12 logical CPUs, 6 torch threads, CPU only, so no GPU synchronisation),
index, 24 queries, frames and settings (`python -m retrieval.benchmark`,
`experiments/stage4_bench/`). Warm: one warm-up pass, then 3 passes of all 24 queries, each timed
alone from text to final decision (both text encoders, scoring, event order, word test). No
caching beyond keeping frame embeddings in memory; nothing is reused between queries.

| | Baseline (77 tokens) | Improvement (trimmed) | Final (fresh build) |
|---|---|---|---|
| Indexed frames | 480 (+480 x 7 evidence views) | same | same |
| Index build | 255.1 s | same | 266.7 s (B/16 99.5, B/32 167.3) |
| On-disk size | 7.92 MB | same | 7.92 MB |
| Cold start, first answer | 12.25 s | 13.58 s | 15.39 s |
| Warm p50 / p95 per query | 416.7 / 804.2 ms | **147.0 / 266.3 ms** | 153.9 / 267.0 ms |

Evidence quality is unchanged: all 24 public and all 121 labelled answers are identical under
both passes. Trade-off: cold start is 1.3 s slower (one-time exactness check, first-use kernel
setup for new sequence lengths); indexing (64% of it the B/32 tile views) is untouched. The final
column is the submitted system rebuilt from scratch (embeddings bit-identical), measured after
`pip install transformers` upgraded huggingface_hub to 2.8.0, so its slower cold start is not
attributed to the code; baseline and improvement were measured back to back.

## Failure analyses

**Q14, false match at V3 52.5 s.** "Show a cyclist riding across the wooden floor of the gym" is
absent. The frame shows the dark-clothed person walking across the gym floor (Q24's person).
Word support at 52.5 s: "gym" +0.047, "cyclist" +0.007, "riding" +0.005, "wooden" -0.0088, so the
weakest word passes the threshold (-0.0126): to CLIP's whole-frame embedding a small walking
person on a large gym floor is compatible with "cyclist". The detector gives "cyclist" 0.042
there, below the real bicycle of Q03 (0.121) but above the real fire hydrant of Q07 (0.010), so no
detector limit separates them. A fix needs evidence about the person itself: a high-resolution
crop of each person, or speed across frames (a cyclist moves several times faster).

**Q19, wrong moment: V4 23.0 s instead of 50.5-52.0 s.** "Show an exchange across the snack table
as the customer in dark sunglasses reaches toward the seller." At 23.0 s the customer stands at
the table with her backpack on, before she bends down; the hands meet at about 51.5-51.7 s
(checked every 0.2 s). The best labelled frame ranks 7th: every frame of her at the table shows the
same people, table and sunglasses, and the reach is a few pixels of arm for under a second.
Single-frame CLIP scores what is present, not what happens between two people. A fix would compare
consecutive frames (arms moving towards each other) or rescore crops of the table densely around
the best candidates.

## Suggestions: one rejected, one changed, one accepted

**Rejected: match another candidate's 20/20 with query-specific checks.** Their public Stage 3
checks, triggered by the queries' wording, scored 20/20 on our labels. On our reworded absent
queries none of their triggers fired (AGENT_LOG 15), and our untouched sets showed that tuning to
the public sentences does not carry over, so we kept only methods that apply to any query. That
is why the score is 18, not 24.

**Changed: event order's video choice.** The first version credited a video for the condition's
best score; set X showed the hallway winning gym queries, because its blue-shirted seller behind a
table of drinks resembles "someone in light blue at the drinks table" in every frame. Crediting
the condition's rise within the video fixed Q24 but left the untouched set Y at 1/9; it was kept
under the pre-stated rule, and the weak Y result is reported.

**Accepted after checking: the trimmed text pass.** The claim that padding cannot change the text
embedding was verified in code at first use and on all 121 labelled answers before the timings
were trusted.

## Reproduce

```
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python -m retrieval.benchmark --index index --queries queries.json --out bench.json [--full-text-pass]
python -m retrieval.run_sets --index index --rule retrieval/rejection_rule.json --out-dir run
```

Per-query evidence and every rejected attempt: `NOTES.md`; AI log: `AGENT_LOG.md` (entries 24-27
for this stage); changes: `CHANGELOG.md`.
