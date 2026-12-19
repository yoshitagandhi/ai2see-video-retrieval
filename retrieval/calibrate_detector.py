"""Fit the detector check's lower limit on calibration items.

    python -m retrieval.calibrate_detector --index index_v2 --out retrieval/rejection_rule_detector.json
    python -m retrieval.calibrate_detector --index index_v2 --extra-sets P,R,S,T,U,V --detector-model owlv2-b16 ...

The detector runs only on answers the word test accepts, since it can only veto.

The current rule (retrieval/rejection_rule.json) is kept as it is; only
min_detector is added. Every calibration item (the author's own present and
absent queries plus Q01-Q13, as for the word test) is searched with the current
system, and the detector scores the answer frame. An answer is wanted when the
object is there and the frame is inside its labelled window. Candidate limits
are "no limit" and every midpoint between neighbouring detector scores of the
answers the word test accepts; the limit with the best balanced accuracy over
all items wins (wanted answers kept, unwanted answers rejected). Ties go to no
limit, then to the limit furthest from any item's score. Queries with no
object phrase (a place such as "the waiting area") are never vetoed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from retrieval.benchmark import load_setup
from retrieval.calibrate import answer_wanted, expand_ids, load_calibration, official_items, set_items
from retrieval.detect import CROPS, DETECTORS, ObjectDetector, detector_evidence, resolve_detector
from retrieval.frames_store import has_frames, load_frame
from retrieval.order import parse_order
from retrieval.rejection import DEFAULT_RULE_PATH

logger = logging.getLogger(__name__)


def choose_limit(rows: list[dict]) -> dict:
    """The detector limit with the best balanced accuracy; rows hold word_accepts, detector and wanted."""
    wanted = np.array([row["wanted"] for row in rows], dtype=bool)
    word = np.array([row["word_accepts"] for row in rows], dtype=bool)
    scores = [row["detector"] for row in rows]
    values = sorted({score for score, ok in zip(scores, word) if ok and score is not None})
    limits = [None] + [(a + b) / 2 for a, b in zip(values[:-1], values[1:])]
    if values:
        limits += [values[0] - 1e-6, values[-1] + 1e-6]
    best = None
    for limit in limits:
        vetoed = np.array([limit is not None and score is not None and score < limit for score in scores])
        accept = word & ~vetoed
        kept = float(accept[wanted].mean()) if wanted.any() else 1.0
        rejected = float((~accept[~wanted]).mean()) if (~wanted).any() else 1.0
        gap = 0.0 if limit is None or not values else float(min(abs(v - limit) for v in values))
        candidate = {"min_detector": None if limit is None else round(float(limit), 4),
                     "balanced_accuracy": round((kept + rejected) / 2, 4),
                     "wanted_kept": int(accept[wanted].sum()), "unwanted_rejected": int((~accept[~wanted]).sum()),
                     "gap": round(gap, 4)}
        key = (candidate["balanced_accuracy"], limit is None, gap)
        if best is None or key > best[0]:
            best = (key, candidate)
    return best[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit the detector check's lower limit.")
    parser.add_argument("--index", required=True)
    parser.add_argument("--rule", default=str(DEFAULT_RULE_PATH))
    parser.add_argument("--calibration", default="eval/calibration_queries.json",
                        help="The author's own calibration queries, or none to score only --extra-ids")
    parser.add_argument("--extra-queries", default="queries.json")
    parser.add_argument("--extra-ids", default="Q01-Q13")
    parser.add_argument("--truth", default="eval/ground_truth.json")
    parser.add_argument("--out", required=True, help="Where to write the rule with min_detector")
    parser.add_argument("--report", default=None, help="Optional JSON with every item's scores")
    parser.add_argument("--crops", choices=CROPS, default="halves", help="Squares the detector looks at")
    parser.add_argument("--verbose", action="store_true", help="Print every item's detector scores")
    parser.add_argument("--extra-sets", default=None, help="Labelled sets from --sets-file to add, e.g. P,R,S,T,U,V")
    parser.add_argument("--sets-file", default="eval/test_sets.json")
    parser.add_argument("--detector-model", default="owlv2-b16",
                        help=f"One of {sorted(DETECTORS)} or a Hugging Face model ID")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    index_dir = Path(args.index)
    if not has_frames(index_dir):
        logger.error("%s has no stored frames; run python -m retrieval.frames_store first", index_dir)
        return 1
    searcher, checker, rule, _ = load_setup(index_dir, True, Path(args.rule))
    detector = ObjectDetector(resolve_detector(args.detector_model), crops=args.crops)
    own = [] if args.calibration == "none" else load_calibration(args.calibration)
    items = own + official_items(args.extra_queries, args.truth, expand_ids(args.extra_ids))
    items += set_items(args.sets_file, [name.strip() for name in args.extra_sets.split(",")] if args.extra_sets else [])
    answers, details = searcher.search([{"id": item["id"], "text": item["text"]} for item in items], rule=rule, evidence=checker)
    rows_by_key = {(frame["video_id"], round(float(frame["time_s"]), 3)): row for row, frame in enumerate(searcher.index.frames)}
    rows = []
    for item, detail in zip(items, details):
        top = detail["top"][0]
        row = rows_by_key[(top["video_id"], round(float(top["time_s"]), 3))]
        order = parse_order(item["text"])
        check_text = order.main if order and (detail.get("order") or {}).get("applied") else item["text"]
        found = {"detector": None, "detector_phrases": {}, "detector_s": None}
        if detail["evidence"]["accepted"]:
            start = time.perf_counter()
            found = detector_evidence(detector, load_frame(index_dir, row), check_text)
            found["detector_s"] = round(time.perf_counter() - start, 3) if found["detector"] is not None else None
        rows.append({"id": item["id"], "text": item["text"], "present": item["present"],
                     "wanted": answer_wanted(item, top), "word_accepts": bool(detail["evidence"]["accepted"]),
                     "top_video": top["video_id"], "top_time_s": top["time_s"], **found})
    best = choose_limit(rows)
    saved = json.loads(Path(args.rule).read_text(encoding="utf-8"))
    saved.update({"min_detector": best["min_detector"], "detector_model": detector.model_id, "detector_crops": detector.crops,
                  "detector": detector.describe(), "detector_calibration": best,
                  "detector_calibrated_on": [row["id"] for row in rows]})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(saved, indent=2), encoding="utf-8")
    if args.verbose:
        print(f"{'id':5} {'wanted':6} {'word':5} {'detector':8} phrases")
        for row in rows:
            detector_text = "-" if row["detector"] is None else f"{row['detector']:.3f}"
            print(f"{row['id']:5} {str(row['wanted']):6} {str(row['word_accepts']):5} {detector_text:8} {row['detector_phrases']}")
    print(f"{len(rows)} items, {sum(row['wanted'] for row in rows)} wanted answers, "
          f"{sum(row['word_accepts'] for row in rows)} accepted by the word test")
    seconds = [row["detector_s"] for row in rows if row.get("detector_s") is not None]
    print(f"\nchosen: {best}")
    print(f"detector {detector.model_id}: {np.mean(seconds):.2f} s per answer frame on average" if seconds else "")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps({"rule": args.out, "best": best, "rows": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
