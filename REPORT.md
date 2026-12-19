# Stage 4 report: event order, speed and an object check

**System.** `main.py index` samples 2 frames/s into two CLIP indexes (ViT-B/16 full frames rank;
ViT-B/32 with six magnified tiles checks words) and stores each frame as a full-HD JPEG.
`main.py search` picks the best frame, handles "X after/before Y" with an event-order step, and
answers `NOT_FOUND` when a query word contradicts the frame (word test) or when the OWLv2 detector
cannot find the query's object in it. Same two commands; MP4s stay outside the repository.

## Results

Right decisions against `eval/ground_truth.json` (correct frame in a labelled window, or
`NOT_FOUND` for an absent object). Each change had a keep rule written before its run and a test
set committed or held out before first use.

| Step | Official 24 | Test on queries not used for that step |
|---|---|---|
| Frozen baseline (Stage 3 system, 0c22ed4) | 15 | order set X: 1/10 |
| 1. Event order (`retrieval/order.py`) | 17 | **X: 3/10** |
| 2. Video chosen by the condition's rise within it | 18 | order set Y: 1/9 (1/9 before) |
| 3. Trimmed text pass (speed) | 18 | all 121 labelled answers identical |
| 4. OWL-ViT B/32 object check, 960 px frames | 18 | not adopted: calibration kept no limit |
| 5. **OWLv2 object check, full-HD frames** | **19** | **Q14-Q24, W, X, Y: 20/44 (15/44 before)** |
| 6. Try the next-best frames when the best fails | 19 | object set Z: 9/12 both; not adopted (more fakes) |

Final: Q01-Q07, Q09-Q11, Q17, Q21-Q24 correct; Q14, Q16, Q18, Q20 correctly `NOT_FOUND`; Q12,
Q13 at the wrong moment; Q08, Q15, Q19 rejected. New wording remains hard: 4/19 on the two order
sets, 9/12 on the untouched object set Z, and 36/68 on six reworded sets before the detector (W,
the one of those not used to fit it, went from 4/14 to 6/14).

**Event order.** The query is split into the event to show and the condition. In each video the
condition's run is the stretch around its best frame above halfway between the video's median
and peak; arrival verbs use its start, leaving verbs ("are gone") its end, other actions its end
for "after" and start for "before". Only frames on the asked-for side can answer, in the video
with the best main-event score plus the condition's rise within it.

**Object check.** The query's object phrases (subject, plus anything worn, held or ridden; places
skipped) are scored by OWLv2 on the two full-HD halves of the answer frame; below 0.155 the answer
becomes `NOT_FOUND`. The limit was fitted on 97 calibration queries; OWLv2 was chosen over OWL-ViT
B/32 and B/16 by calibration score.

## Bottleneck, improvement and measurements

Repeated search was dominated by text encoding: the word test re-encodes each query with every
object word left out. open_clip runs the text transformer over 77 positions; our texts use 10-30.
The transformer is causal and the embedding is read at the end-of-text token, so running only the
positions the batch needs gives the same result; the encoder checks this against open_clip at
first use (difference 0.0) and falls back otherwise.

Same laptop (AMD Ryzen, 12 logical CPUs, 6 torch threads, CPU only, so no GPU synchronisation),
index, 24 queries and settings (`python -m retrieval.benchmark`, `experiments/stage4_bench/`).
Warm: one warm-up pass, then 3 passes of all 24 queries, each timed alone from text to final
decision (text encoders, scoring, event order, word test and, in the last column, the detector).
No caching beyond frame embeddings in memory; nothing is reused between queries.

| | Baseline (77 tokens) | Improvement (trimmed) | Final submitted (+ OWLv2) |
|---|---|---|---|
| Indexed frames | 480 (+480 x 7 evidence views) | same | same, plus 480 stored frames |
| Index build | 255.1 s | same | 259.8 s (B/16 94.2, B/32 150.9, frames 14.7) |
| On-disk size | 7.92 MB | same | 222.6 MB (214.7 MB of it frames) |
| Cold start, first answer | 12.25 s | 13.58 s | 18.84 s |
| Warm p50 / p95 per query | 416.7 / 804.2 ms | **147.0 / 266.3 ms** | 12,201 / 12,962 ms |

The improvement left evidence quality unchanged: all 24 public and 121 labelled answers are
identical under both text passes; it costs 1.3 s of cold start (one-time check, first-use kernel
setup). The detector then trades speed for accuracy: about 12 s per answer it checks on this CPU,
which is why `--no-detector` keeps the fast mode (18/24, 154 ms p50). Final measurements were taken
after installing transformers (huggingface_hub upgraded to 2.8.0).

## Failure analyses

**Q08, lost to the detector at V3 44.5 s.** "Find the silver drink dispensers on a table near the
gym bleachers": the word test accepted the right frame, but OWLv2's best box for "silver drink
dispensers" scored 0.091, below 0.155. The dispensers are a few dozen pixels wide on the far table
and partly behind people, and "drink dispenser" is a rare object name; the reworded T06 ("silver
beverage dispensers") fails the same way (0.085). One limit for every object is the cause: it
was set where it removes most fakes, and small, rarely named objects sit under it. Tiles would
show the table larger but cost about 38 s per answer here.

**Q19, wrong moment: V4 23.0 s instead of 50.5-52.0 s (now `NOT_FOUND`).** "Show an exchange across
the snack table as the customer in dark sunglasses reaches toward the seller." At 23.0 s the
customer stands at the table with her backpack on, before she bends down; the hands meet at about
51.5-51.7 s. The best labelled frame ranks 7th: every frame of her at the table shows the same
people, table and sunglasses, and the reach is a few pixels of arm for under a second. The detector
now rejects the answer because an "exchange" is not an object, which is right for the wrong
frame but would also reject the right one. A fix needs motion between frames (arms moving towards
each other) or dense crops of the table around the best candidates.

## Suggestions: rejected, changed, accepted

**Rejected: match another candidate's 20/20 with query-specific checks.** Their public Stage 3
checks, triggered by the queries' wording, scored 20/20 on our labels; on our reworded absent
queries none of their triggers fired (AGENT_LOG 15), so we kept only methods that apply to any
query, and the score is 19, not 24.

**Changed: two of our own plans.** Event order first credited a video for the condition's best
score; set X showed the hallway's blue-shirted seller winning gym queries, so the credit became
the condition's rise within the video (Q24 fixed, untouched Y unchanged at 1/9). The detector plan
named four candidates; the tiled OWLv2 run was stopped because at about 38 s per answer it could
not be used, a deviation recorded in NOTES.md.

**Accepted after checking: the trimmed text pass**, verified in code at first use and on all 121
labelled answers before its timings were trusted.

## Reproduce

```
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json [--no-detector]
python -m retrieval.benchmark --index index --queries queries.json --out bench.json [--full-text-pass]
python -m retrieval.run_sets --index index --rule retrieval/rejection_rule.json --out-dir run
```

Evidence for every step and rejected attempt: `NOTES.md`; AI log: `AGENT_LOG.md` (entries 24-28);
changes: `CHANGELOG.md`.
