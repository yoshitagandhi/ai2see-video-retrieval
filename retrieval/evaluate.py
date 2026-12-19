"""Measure retrieval against hand-labelled time windows.

For every query the whole score vector over the index is ranked, and the
following are reported:
  hit_at_1      the top frame lies inside a labelled window
  hit_at_5      one of the top five frames does
  correct_rank  rank of the best frame inside a window (1 is best)
  margin        best correct score minus best wrong score; positive means the
                answer is right, and a larger value means it is less fragile
Several indexes (for example built with different resize modes), prompt modes
and view-pooling rules can be compared in one run, and a contact sheet of one
query's top-ranked frames per setting can be drawn to compare the same evidence
before and after a change. Queries labelled absent (no windows) have no
correct frame to rank, so they are skipped here and scored by
retrieval/check_answers.py instead. The labels are never used by main.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from retrieval.index_store import load_index
from retrieval.search import POOLING_MODES, PROMPT_MODES, Searcher, load_queries

logger = logging.getLogger(__name__)


def load_truth(path: str | Path) -> dict[str, list[dict]]:
    """Read ground_truth.json into {query_id: [window, ...]}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    truth = {}
    for item in data["queries"]:
        for window in item["windows"]:
            if window["end_s"] < window["start_s"]:
                raise ValueError(f"Window for {item['id']} ends before it starts")
        truth[str(item["id"])] = item["windows"]
    return truth


def correct_mask(frames: list[dict], windows: list[dict]) -> np.ndarray:
    """True for every indexed frame that falls inside one of the windows."""
    return np.array([
        any(frame["video_id"] == w["video_id"] and w["start_s"] <= frame["time_s"] <= w["end_s"] for w in windows)
        for frame in frames
    ])


def score_query(scores: np.ndarray, frames: list[dict], windows: list[dict], views: np.ndarray | None = None) -> dict:
    """Rank one query's scores and compare them with its labelled windows."""
    correct = correct_mask(frames, windows)
    if not correct.any():
        return {"error": "no indexed frame lies inside the labelled windows"}
    order = np.argsort(-scores, kind="stable")
    correct_in_order = correct[order]
    rank = int(np.argmax(correct_in_order)) + 1
    best_correct = float(scores[correct].max())
    top5 = []
    for row in order[:5]:
        record = {**frames[row], "score": round(float(scores[row]), 4), "correct": bool(correct[row])}
        if views is not None:
            record["view"] = int(views[row])
        top5.append(record)
    result = {
        "top_frame": {**frames[order[0]], "score": round(float(scores[order[0]]), 4)},
        "top5": top5,
        "hit_at_1": bool(correct_in_order[0]),
        "hit_at_5": bool(correct_in_order[:5].any()),
        "correct_rank": rank,
        "best_correct_score": round(best_correct, 4),
        "margin": None,
        "best_wrong_frame": None,
    }
    if (~correct).any():
        wrong_row = int(order[np.argmax(~correct_in_order)])
        result["margin"] = round(best_correct - float(scores[wrong_row]), 4)
        result["best_wrong_frame"] = {**frames[wrong_row], "score": round(float(scores[wrong_row]), 4)}
    return result


def summarise(per_query: dict[str, dict]) -> dict:
    """Aggregate per-query results into a few comparable numbers."""
    valid = [r for r in per_query.values() if "error" not in r]
    margins = [r["margin"] for r in valid if r["margin"] is not None]
    return {
        "queries": len(valid),
        "hit_at_1": sum(r["hit_at_1"] for r in valid),
        "hit_at_5": sum(r["hit_at_5"] for r in valid),
        "mrr": round(float(np.mean([1.0 / r["correct_rank"] for r in valid])), 4) if valid else None,
        "mean_margin": round(float(np.mean(margins)), 4) if margins else None,
        "min_margin": round(float(min(margins)), 4) if margins else None,
    }


def evaluate(
    index_dirs: list[str], queries_path, truth_path, prompt_modes: list[str], poolings: list[str] | None = None
) -> list[dict]:
    """Evaluate every (index, prompt mode, pooling) combination, loading each CLIP model once."""
    from retrieval.encoder import ClipEncoder

    poolings = poolings or ["full"]
    queries = load_queries(queries_path)
    truth = load_truth(truth_path)
    labelled = [q for q in queries if truth.get(q["id"])]
    if not labelled:
        raise ValueError("None of the queries has a labelled window")

    encoders: dict[tuple[str, str], ClipEncoder] = {}
    runs = []
    for index_dir in index_dirs:
        index = load_index(index_dir)
        key = (index.manifest["encoder"]["model_name"], index.manifest["encoder"]["pretrained"])
        if key not in encoders:
            encoders[key] = ClipEncoder(*key)
        view_count = int(index.embeddings.shape[1])
        for mode in prompt_modes:
            searcher = Searcher(index, encoders[key], mode)
            texts = [q["text"] for q in labelled]
            shared_view_scores = searcher.view_scores(texts)
            for pooling in poolings:
                if view_count == 1 and pooling != "full":
                    continue
                searcher.pooling = pooling
                view_scores = searcher.view_scores(texts) if pooling == "focus" else shared_view_scores
                scores, views = searcher.pool(view_scores)
                per_query = {
                    q["id"]: score_query(row, index.frames, truth[q["id"]], view_row)
                    for q, row, view_row in zip(labelled, scores, views)
                }
                runs.append({
                    "index": str(index_dir),
                    "resize_mode": index.manifest["encoder"].get("resize_mode", "letterbox"),
                    "views_per_frame": view_count,
                    "prompt_mode": mode,
                    "pooling": pooling,
                    "summary": summarise(per_query),
                    "per_query": per_query,
                })
    return runs


def evidence_sheet(runs: list[dict], query_id: str, videos_dir, out_path) -> None:
    """Draw the top-5 frames of one query for every run, one row per run."""
    from retrieval.contact_sheet import build_contact_sheet
    import cv2

    tiles, captions = [], {}
    for run in runs:
        result = run["per_query"].get(query_id, {})
        label = f"{Path(run['index']).name}/{run['pooling']}"
        for rank, frame in enumerate(result.get("top5", []), start=1):
            tile_id = f"{label} #{rank}"
            tiles.append({"id": tile_id, "status": "FOUND", "video_id": frame["video_id"],
                          "time_s": frame["time_s"], "score": frame["score"]})
            view = frame.get("view", 0)
            captions[tile_id] = (f"{'CORRECT' if frame['correct'] else 'wrong'} - "
                                 f"{'full frame' if view == 0 else f'tile {view}'}")
    if not tiles:
        raise ValueError(f"No ranked frames recorded for {query_id}")
    sheet = build_contact_sheet(videos_dir, tiles, captions, columns=5)
    if not cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise IOError(f"Could not write {out_path}")
    logger.info("Saved evidence sheet for %s to %s", query_id, out_path)


def main() -> int:
    """Command line: compare indexes and prompt modes against ground_truth.json."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval against labelled time windows.")
    parser.add_argument("--index", nargs="+", required=True, help="One or more index folders")
    parser.add_argument("--queries", required=True)
    parser.add_argument("--truth", default="eval/ground_truth.json")
    parser.add_argument("--prompt-mode", nargs="+", choices=PROMPT_MODES, default=["caption"])
    parser.add_argument("--pooling", nargs="+", choices=POOLING_MODES, default=["full"])
    parser.add_argument("--out", default=None, help="Optional JSON file for the full results")
    parser.add_argument("--sheet-query", default=None, help="Query ID whose top-5 frames to draw per run")
    parser.add_argument("--videos", default=None, help="Video folder, needed with --sheet-query")
    parser.add_argument("--sheet-out", default="evidence_sheet.jpg")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        runs = evaluate(args.index, args.queries, args.truth, args.prompt_mode, args.pooling)
        if args.sheet_query:
            if not args.videos:
                raise ValueError("--sheet-query needs --videos")
            evidence_sheet(runs, args.sheet_query, args.videos, args.sheet_out)
    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        return 1

    print("\nindex            views prompt   pooling hit@1  hit@5  MRR     mean margin  min margin")
    for run in runs:
        s = run["summary"]
        print(f"{run['index'][:16]:16} {run['views_per_frame']:<5} {run['prompt_mode']:8} {run['pooling']:7} "
              f"{s['hit_at_1']}/{s['queries']}   {s['hit_at_5']}/{s['queries']}   {s['mrr']:<7} "
              f"{s['mean_margin']!s:12} {s['min_margin']!s}")
    print("\nper query: rank of best correct frame (margin)")
    for run in runs:
        cells = "  ".join(
            f"{qid}:{r['correct_rank']}({r['margin']:+.4f})" if "error" not in r and r["margin"] is not None
            else f"{qid}:{r.get('correct_rank', '-')}"
            for qid, r in run["per_query"].items()
        )
        print(f"  {Path(run['index']).name[:12]:12} {run['pooling']:5} {cells}")

    if args.out:
        Path(args.out).write_text(json.dumps(runs, indent=2), encoding="utf-8")
        logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
