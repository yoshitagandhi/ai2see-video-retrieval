"""Dump every frame's score for chosen queries, to see how scores move over time.

    python -m retrieval.score_curve --index index_v2 --queries queries.json --ids Q12,Q13,Q19 --out curves.json

For each query the file holds, per frame, the ranking model's score (the search
index, full frame) and, when the index has an evidence/ subfolder, the evidence
model's score with focus pooling. It is a diagnostic: nothing in main.py reads it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from retrieval.index_store import load_index
from retrieval.search import PROMPT_MODES, Searcher, check_same_frames, default_evidence, load_queries

logger = logging.getLogger(__name__)


def score_curves(index_dir, queries_path, ids: list[str], prompt_mode: str = "caption") -> dict:
    """Per-frame scores of the chosen queries under the ranking and evidence models."""
    from retrieval.encoder import ClipEncoder

    queries = {q["id"]: q for q in load_queries(queries_path)}
    missing = [query_id for query_id in ids if query_id not in queries]
    if missing:
        raise ValueError(f"Unknown query IDs: {missing}")
    texts = [queries[query_id]["text"] for query_id in ids]

    index = load_index(index_dir)
    encoder = ClipEncoder(index.manifest["encoder"]["model_name"], index.manifest["encoder"]["pretrained"])
    ranking = Searcher(index, encoder, prompt_mode, "full").score(texts)
    curves = {"ranking_model": encoder.model_name, "frames": index.frames, "queries": {}}

    evidence_dir = default_evidence(index_dir)
    evidence = None
    if evidence_dir:
        second = load_index(evidence_dir)
        check_same_frames(index, second)
        second_encoder = ClipEncoder(second.manifest["encoder"]["model_name"], second.manifest["encoder"]["pretrained"])
        evidence = Searcher(second, second_encoder, prompt_mode, "focus").score(texts)
        curves["evidence_model"] = second_encoder.model_name

    for row, query_id in enumerate(ids):
        curves["queries"][query_id] = {
            "text": queries[query_id]["text"],
            "ranking": [round(float(value), 5) for value in ranking[row]],
            "evidence": None if evidence is None else [round(float(value), 5) for value in evidence[row]],
        }
    return curves


def main() -> int:
    """Command line: write the score curves to a JSON file."""
    parser = argparse.ArgumentParser(description="Dump per-frame scores for chosen queries.")
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--ids", required=True, help="Comma-separated query IDs")
    parser.add_argument("--prompt-mode", choices=PROMPT_MODES, default="caption")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        curves = score_curves(args.index, args.queries, [part.strip() for part in args.ids.split(",") if part.strip()],
                              args.prompt_mode)
    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        return 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(curves), encoding="utf-8")
    logger.info("Wrote score curves for %d queries over %d frames to %s", len(curves["queries"]), len(curves["frames"]), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
