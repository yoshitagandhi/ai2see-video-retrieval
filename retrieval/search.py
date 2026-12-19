"""Search a saved frame index with natural-language queries.

Each query is encoded with the same CLIP model that built the index (read from
the manifest). Its score against every frame is the cosine similarity of the
two unit vectors, so higher means a closer match. The single highest-scoring
frame across all videos is returned as the answer.

When the index holds several views per frame (the full frame plus tiles), the
view scores are pooled into one frame score:
  full  the full-frame view only (identical to an index without tiles)
  max   the best of all views
  mix   the mean of the full-frame score and the best tile score
  focus like mix, but tiles are scored against the query's target phrase only
        (the words before its first context marker such as "on" or "near"),
        so a large context object filling a tile cannot outscore a small target

The score is only a ranking score: it ranges from -1 to 1, is not a
probability, and is only comparable between frames for the same model and pooling.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
from pathlib import Path

import numpy as np

from retrieval.index_store import FrameIndex, load_index

logger = logging.getLogger(__name__)

PROMPT_MODES = ("raw", "caption")
POOLING_MODES = ("full", "max", "mix", "focus")
CONTEXT_MARKERS = (
    " on ", " near ", " next to ", " beside ", " between ", " behind ", " at the ",
    " in front of ", " to the left of ", " to the right of ", " under ",
)
LEADING_INSTRUCTION = re.compile(
    r"^\s*(please\s+)?(find|show|locate|search\s+for|look\s+for|identify|give)(\s+me)?\s+", re.IGNORECASE
)


def load_queries(path: str | Path) -> list[dict]:
    """Read a JSON array of {id, text} objects and check its structure."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Queries file must contain a JSON array")
    queries = []
    for position, item in enumerate(data):
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            raise ValueError(f"Query at position {position} needs 'id' and 'text'")
        queries.append({"id": str(item["id"]), "text": str(item["text"])})
    return queries


def to_prompt(text: str, mode: str) -> str:
    """Turn a query into the text given to CLIP.

    raw:     the query exactly as written.
    caption: drop a leading instruction such as "Find" or "Show me" and the
             final full stop, then prefix "a photo of", because CLIP was
             trained on image captions rather than commands.
    """
    if mode == "raw":
        return text
    if mode == "caption":
        description = LEADING_INSTRUCTION.sub("", text).strip().rstrip(".")
        return f"a photo of {description}" if description else text
    raise ValueError(f"Unknown prompt mode '{mode}', expected one of {PROMPT_MODES}")


def target_phrase(text: str) -> str:
    """The part of a query that names what to find, without its location context.

    "Find a camouflage-pattern backpack resting on a black bench." gives
    "a camouflage-pattern backpack resting". Queries without a context marker,
    or whose target would be a single word, are returned whole (minus any
    leading instruction and final full stop).
    """
    description = LEADING_INSTRUCTION.sub("", text).strip().rstrip(".")
    lowered = f" {description.lower()} "
    positions = [lowered.find(marker) for marker in CONTEXT_MARKERS]
    positions = [position for position in positions if position > 0]
    if not positions:
        return description
    target = description[:min(positions)].strip(" ,")
    return target if len(target.split()) >= 2 else description


class Searcher:
    """Scores queries against every frame of a loaded index."""

    def __init__(self, index: FrameIndex, encoder, prompt_mode: str = "raw", pooling: str = "full"):
        expected = (index.manifest["encoder"]["model_name"], index.manifest["encoder"]["pretrained"])
        actual = (encoder.model_name, encoder.pretrained)
        if expected != actual:
            raise ValueError(f"Index was built with {expected} but the encoder is {actual}")
        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"Unknown prompt mode '{prompt_mode}'")
        if pooling not in POOLING_MODES:
            raise ValueError(f"Unknown pooling '{pooling}', expected one of {POOLING_MODES}")
        self.index = index
        self.encoder = encoder
        self.prompt_mode = prompt_mode
        self.pooling = pooling

    def view_scores(self, texts: list[str]) -> np.ndarray:
        """Cosine similarity of every query with every view of every frame: (Q, N, V).

        With focus pooling, tile views (1 and up) are scored against the target
        phrase instead of the whole query; view 0 always uses the whole query.
        """
        prompts = [to_prompt(text, self.prompt_mode) for text in texts]
        if self.pooling != "focus" or self.index.embeddings.shape[1] == 1:
            return np.einsum("qd,nvd->qnv", self.encoder.encode_texts(prompts), self.index.embeddings)
        targets = [to_prompt(target_phrase(text), self.prompt_mode) for text in texts]
        vectors = self.encoder.encode_texts(prompts + targets)
        full = np.einsum("qd,nd->qn", vectors[:len(texts)], self.index.embeddings[:, 0, :])
        tiles = np.einsum("qd,nvd->qnv", vectors[len(texts):], self.index.embeddings[:, 1:, :])
        return np.concatenate([full[..., None], tiles], axis=-1)

    def pool(self, view_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Collapse (Q, N, V) view scores into (Q, N) frame scores and the view that decided each."""
        full = view_scores[..., 0]
        if self.pooling == "full" or view_scores.shape[-1] == 1:
            return full, np.zeros(full.shape, dtype=int)
        if self.pooling == "max":
            return view_scores.max(axis=-1), view_scores.argmax(axis=-1)
        tiles = view_scores[..., 1:]
        assert self.pooling in ("mix", "focus")
        return 0.5 * (full + tiles.max(axis=-1)), tiles.argmax(axis=-1) + 1

    def score(self, texts: list[str]) -> np.ndarray:
        """Return a (num_queries, num_frames) matrix of pooled frame scores."""
        return self.pool(self.view_scores(texts))[0]

    def frame_record(self, row: int, score: float, view: int | None = None) -> dict:
        """Describe one index row as an answer-style record."""
        frame = self.index.frames[row]
        record = {"video_id": frame["video_id"], "time_s": frame["time_s"], "score": round(float(score), 4)}
        if view is not None:
            record["view"] = int(view)
        return record

    def search(self, queries: list[dict], top_k: int = 5, rule=None) -> tuple[list[dict], list[dict]]:
        """Return the answers in input order, plus top-k details for analysis.

        With a rejection rule (retrieval.rejection.RejectionRule), each query's
        evidence signals are measured at its best frame and the answer becomes
        {"id", "status": "NOT_FOUND"} when the rule does not accept them.
        """
        if not queries:
            return [], []
        scores, views = self.pool(self.view_scores([query["text"] for query in queries]))
        answers, details = [], []
        for query, row_scores, row_views in zip(queries, scores, views):
            ranked = np.argsort(-row_scores, kind="stable")[:top_k]
            best = self.frame_record(int(ranked[0]), row_scores[ranked[0]])
            evidence = None
            if rule is None:
                answers.append({"id": query["id"], "status": "FOUND", **best})
            else:
                from retrieval.rejection import evidence_features

                evidence = evidence_features(self, query["text"], row_scores)
                evidence["accepted"] = rule.accepts(evidence)
                if evidence["accepted"]:
                    answers.append({"id": query["id"], "status": "FOUND", **best})
                else:
                    answers.append({"id": query["id"], "status": "NOT_FOUND"})
            details.append({
                "id": query["id"],
                "text": query["text"],
                "prompt": to_prompt(query["text"], self.prompt_mode),
                "tile_prompt": to_prompt(target_phrase(query["text"]), self.prompt_mode) if self.pooling == "focus" else None,
                "top": [self.frame_record(int(row), row_scores[row], row_views[row]) for row in ranked],
                "evidence": evidence,
            })
        return answers, details

    def measure_latency(self, queries: list[dict], rounds: int = 5) -> dict:
        """Warm query latency.

        After one warm-up call, every query is timed alone, `rounds` times over,
        and the median (p50) and 95th percentile (p95) are reported. The whole
        query list is also timed as one batch to show per-query throughput.
        """
        if not queries or rounds < 1:
            return {}
        self.search(queries[:1])
        timings_ms = []
        for _ in range(rounds):
            for query in queries:
                start = time.perf_counter()
                self.search([query], top_k=1)
                timings_ms.append(1000 * (time.perf_counter() - start))
        start = time.perf_counter()
        self.search(queries, top_k=1)
        batch_ms = 1000 * (time.perf_counter() - start)
        return {
            "queries_timed": len(timings_ms),
            "rounds": rounds,
            "p50_ms": round(float(np.percentile(timings_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(timings_ms, 95)), 2),
            "mean_ms": round(statistics.mean(timings_ms), 2),
            "max_ms": round(max(timings_ms), 2),
            "batch_ms_per_query": round(batch_ms / len(queries), 2),
            "note": "single query after warm-up: prompt, tokenise, text encoding, similarity over all frames, ranking",
        }


def check_weights(manifest_encoder: dict, encoder) -> str:
    """Compare the weights revision recorded in the index with the one loaded now."""
    from retrieval.encoder import weights_identity

    expected = (manifest_encoder.get("weights") or {}).get("revision")
    current = weights_identity(encoder.weights_source).get("revision")
    if not expected or not current:
        return "unknown"
    if expected != current:
        logger.warning("Index was built with weights revision %s but %s is loaded now", expected, current)
        return "mismatch"
    return "match"


def run_search(
    index_dir, queries_path, out_path, details_path=None, prompt_mode: str = "raw",
    latency_rounds: int = 5, pooling: str = "full", rule_path=None,
) -> list[dict]:
    """Load an index and queries, answer every query and write answers.json."""
    from retrieval.encoder import ClipEncoder

    index = load_index(index_dir)
    queries = load_queries(queries_path)

    start = time.perf_counter()
    encoder = ClipEncoder(index.manifest["encoder"]["model_name"], index.manifest["encoder"]["pretrained"])
    load_seconds = time.perf_counter() - start
    weights_check = check_weights(index.manifest["encoder"], encoder)

    rule = None
    if rule_path:
        from retrieval.rejection import RejectionRule

        rule = RejectionRule.load(rule_path)
        if (rule.prompt_mode, rule.pooling) != (prompt_mode, pooling):
            logger.warning("Rejection rule was calibrated with %s/%s but search uses %s/%s",
                           rule.prompt_mode, rule.pooling, prompt_mode, pooling)
    searcher = Searcher(index, encoder, prompt_mode, pooling)
    start = time.perf_counter()
    answers, details = searcher.search(queries, rule=rule)
    search_seconds = time.perf_counter() - start

    Path(out_path).write_text(json.dumps(answers, indent=2), encoding="utf-8")
    logger.info("Wrote %d answers to %s", len(answers), out_path)

    if details_path:
        report = {
            "prompt_mode": prompt_mode,
            "pooling": pooling,
            "views_per_frame": int(index.embeddings.shape[1]),
            "weights_check": weights_check,
            "model_load_s": round(load_seconds, 3),
            "rejection_rule": None if rule is None else {"path": str(rule_path), "feature": rule.feature,
                                                         "threshold": rule.threshold},
            "search_all_queries_s": round(search_seconds, 3),
            "not_found": sum(answer["status"] == "NOT_FOUND" for answer in answers),
            "warm_query_latency": searcher.measure_latency(queries, latency_rounds),
            "frames_searched": len(index.frames),
            "view_note": "view 0 is the full frame; views 1 and up are tiles, row by row from the top left",
            "score_meaning": "cosine similarity between query and frame embeddings, -1 to 1, higher is better, not a probability",
            "queries": details,
        }
        Path(details_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Wrote search details to %s", details_path)
    return answers


def main() -> None:
    """Command-line check: answer a queries file against a saved index."""
    parser = argparse.ArgumentParser(description="Search a saved frame index.")
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--details", default=None, help="Optional JSON with top-5 frames and latency")
    parser.add_argument("--prompt-mode", choices=PROMPT_MODES, default="raw")
    parser.add_argument("--pooling", choices=POOLING_MODES, default="full")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    answers = run_search(args.index, args.queries, args.out, args.details, args.prompt_mode, pooling=args.pooling)
    for answer in answers:
        if answer["status"] == "FOUND":
            logger.info("%s -> %s at %.1f s (score %.4f)", answer["id"], answer["video_id"], answer["time_s"], answer["score"])
        else:
            logger.info("%s -> NOT_FOUND", answer["id"])


if __name__ == "__main__":
    main()
