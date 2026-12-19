"""Run one search setup on every labelled query set and count right decisions.

    python -m retrieval.run_sets --index index_v2 --rule retrieval/rejection_rule.json --out-dir experiments/run

The models are loaded once. For each set in eval/test_sets.json the answers are
written to OUT_DIR/<set>_answers.json and scored with retrieval/check_answers.py
(correct, wrong place, missed, false match, correct NOT_FOUND). The prompt mode
and pooling come from the rule file unless given. main.py never reads the labels.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from retrieval.check_answers import load_labels, score_file
from retrieval.index_store import load_index
from retrieval.rejection import RejectionRule
from retrieval.search import (POOLING_MODES, PROMPT_MODES, Searcher, attach_detector, check_same_frames, default_evidence,
                              load_queries)

logger = logging.getLogger(__name__)


def run_sets(index_dir, rule_path, out_dir, sets_path="eval/test_sets.json", prompt_mode=None, pooling=None,
             evidence_index=None, evidence_pooling="focus", order=True, only=None, order_condition="contrast",
             trim_text=True) -> dict:
    """Answer and score every set (or only the named ones); return {set name: counts}."""
    from retrieval.encoder import ClipEncoder

    rule = RejectionRule.load(rule_path)
    prompt_mode = prompt_mode or rule.prompt_mode
    pooling = pooling or rule.pooling
    index = load_index(index_dir)
    encoder = ClipEncoder(index.manifest["encoder"]["model_name"], index.manifest["encoder"]["pretrained"], trim_text=trim_text)
    searcher = Searcher(index, encoder, prompt_mode, pooling, order=order, order_condition=order_condition)
    detector_status = attach_detector(searcher, index_dir, rule)
    evidence_dir = evidence_index or default_evidence(index_dir)
    checker = None
    if evidence_dir:
        second = load_index(evidence_dir)
        check_same_frames(index, second)
        second_encoder = ClipEncoder(second.manifest["encoder"]["model_name"], second.manifest["encoder"]["pretrained"],
                                     trim_text=trim_text)
        checker = Searcher(second, second_encoder, prompt_mode, evidence_pooling)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for entry in json.loads(Path(sets_path).read_text(encoding="utf-8"))["sets"]:
        if only and entry["name"] not in only:
            continue
        queries = load_queries(entry["queries"])
        start = time.perf_counter()
        answers, _ = searcher.search(queries, rule=rule, evidence=checker)
        seconds = time.perf_counter() - start
        (out / f"{entry['name']}_answers.json").write_text(json.dumps(answers, indent=2), encoding="utf-8")
        scored = score_file(answers, load_labels(entry["truth"]))
        results[entry["name"]] = {**scored["counts"], "per_query": scored["per_query"], "search_s": round(seconds, 2)}
    summary = {"index": str(index_dir), "rule": str(rule_path), "prompt_mode": prompt_mode, "pooling": pooling,
               "evidence_index": str(evidence_dir) if evidence_dir else None, "event_order": order,
               "order_condition": order_condition, "text_pass": "trimmed" if trim_text else "full",
               "text_trim_check": encoder.trim_check, "detector": detector_status, "min_detector": rule.min_detector,
               "sets": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    """Command line: print right decisions per set."""
    parser = argparse.ArgumentParser(description="Score one search setup on every labelled query set.")
    parser.add_argument("--index", required=True)
    parser.add_argument("--rule", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sets", default="eval/test_sets.json")
    parser.add_argument("--prompt-mode", choices=PROMPT_MODES, default=None, help="Default: the rule's prompt mode")
    parser.add_argument("--pooling", choices=POOLING_MODES, default=None, help="Default: the rule's pooling")
    parser.add_argument("--evidence-index", default=None)
    parser.add_argument("--no-order", action="store_true", help="Search 'X after Y' queries as one description")
    parser.add_argument("--only", nargs="+", default=None, help="Names of the sets to run (default: all)")
    parser.add_argument("--order-condition", choices=("contrast", "peak"), default="contrast")
    parser.add_argument("--full-text-pass", action="store_true", help="Encode text over all 77 token positions")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        summary = run_sets(args.index, args.rule, args.out_dir, args.sets, args.prompt_mode, args.pooling, args.evidence_index,
                           order=not args.no_order, only=args.only, order_condition=args.order_condition,
                           trim_text=not args.full_text_pass)
    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        return 1
    print(f"\nprompts={summary['prompt_mode']} rule={summary['rule']} event_order={summary['event_order']} "
          f"order_condition={summary['order_condition']} text={summary['text_pass']} detector={summary['detector']}")
    print("set       queries right  correct wrong_loc missed false_match correct_reject search_s")
    total_right = total = 0
    for name, c in summary["sets"].items():
        print(f"{name:9} {c['queries']:<7} {c['right_decisions']:<6} {c['correct']:<7} {c['wrong_location']:<9} "
              f"{c['missed']:<6} {c['false_match']:<11} {c['correct_reject']:<14} {c['search_s']}")
        total_right += c["right_decisions"]
        total += c["queries"]
    print(f"{'all':9} {total:<7} {total_right}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
