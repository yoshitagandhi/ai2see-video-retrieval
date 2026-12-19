"""Measure one search setup the way Stage 4 asks, so a baseline and a change can be compared.

    python -m retrieval.benchmark --index index_v2 --queries queries.json --out experiments/stage4_bench/final.json
    python -m retrieval.benchmark --index index_v2 --queries queries.json --out experiments/stage4_bench/baseline.json --full-text-pass

The setup is main.py's default search: ViT-B/16 full frames rank, the ViT-B/32
evidence index runs the word test, the rejection rule (default or --rule)
decides NOT_FOUND, with the object detector when the rule uses one, and event
order is on. Reported:

  frames         frames in the search index and in the evidence index
  build          index build time recorded in each manifest when the index was
                 built (decoding, CLIP encoding and model loading), or, with
                 --build-videos, the wall time of a fresh `main.py index` run
  disk_bytes     size on disk of the index folder, evidence index included
  cold_start     wall time of a fresh `python main.py search` process that
                 answers the first query: interpreter start, imports, loading
                 both models and both indexes, one search with the word test, and
                 writing answers.json (median of --cold-runs runs; the operating
                 system's file cache is warm after the first run)
  warm           after one warm-up pass over the whole query list, --passes
                 passes (at least 3), each query timed alone from its text to the
                 final FOUND/NOT_FOUND decision: prompt building and text
                 encoding for both models, scoring every frame, event order, the
                 word test and the rule. p50, p95, mean and max over all timings

Caching: frame embeddings are loaded into memory once and reused by every query,
as in main.py. Nothing computed for a query is kept for the next one: every pass
encodes every text again, and no answers are reused. When the device is a GPU
it is synchronised before each time is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from retrieval.index_store import load_index
from retrieval.rejection import DEFAULT_RULE_PATH, RejectionRule
from retrieval.search import Searcher, attach_detector, check_same_frames, default_evidence, load_queries

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]


def folder_bytes(folder: Path) -> int:
    """Total size of every file under a folder."""
    return sum(path.stat().st_size for path in Path(folder).rglob("*") if path.is_file())


def manifest_build(index_dir: Path) -> dict:
    """Build time recorded in an index's manifest, in seconds."""
    manifest = json.loads((Path(index_dir) / "manifest.json").read_text(encoding="utf-8"))
    timing = manifest.get("timing_s", {})
    total = float(timing.get("indexing_total", 0.0)) + float(timing.get("model_load", 0.0))
    return {"model": manifest["encoder"]["model_name"], "frames": len(manifest.get("frames", [])) or None,
            "total_s": round(total, 2), "timing_s": timing}


def synchronise(device: str) -> None:
    """Wait for queued GPU work so a time read afterwards includes it."""
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def percentile(values: list[float], share: float) -> float:
    return round(float(np.percentile(values, share)), 2)


def load_setup(index_dir: Path, trim_text: bool, rule_path: Path):
    """The searcher, evidence searcher and rule main.py's default search uses."""
    from retrieval.encoder import ClipEncoder

    rule = RejectionRule.load(rule_path)
    index = load_index(index_dir)
    encoder = ClipEncoder(index.manifest["encoder"]["model_name"], index.manifest["encoder"]["pretrained"], trim_text=trim_text)
    searcher = Searcher(index, encoder, rule.prompt_mode, rule.pooling)
    checker = None
    evidence_dir = default_evidence(index_dir)
    if evidence_dir:
        second = load_index(evidence_dir)
        check_same_frames(index, second)
        second_encoder = ClipEncoder(second.manifest["encoder"]["model_name"], second.manifest["encoder"]["pretrained"],
                                     trim_text=trim_text)
        checker = Searcher(second, second_encoder, rule.prompt_mode, "focus")
    attach_detector(searcher, index_dir, rule)
    return searcher, checker, rule, evidence_dir


def warm_latency(searcher, checker, rule, queries: list[dict], passes: int) -> tuple[dict, list[dict]]:
    """Time every query alone over `passes` passes after one warm-up pass; return the summary and first-pass answers."""
    device = getattr(searcher.encoder, "device", "cpu")
    for query in queries:
        searcher.search([query], rule=rule, evidence=checker)
    timings, per_query, first_answers, passes_s = [], {query["id"]: [] for query in queries}, [], []
    for number in range(passes):
        pass_start = time.perf_counter()
        for query in queries:
            synchronise(device)
            start = time.perf_counter()
            answers, _ = searcher.search([query], rule=rule, evidence=checker)
            synchronise(device)
            elapsed_ms = 1000 * (time.perf_counter() - start)
            timings.append(elapsed_ms)
            per_query[query["id"]].append(round(elapsed_ms, 1))
            if number == 0:
                first_answers.extend(answers)
        passes_s.append(round(time.perf_counter() - pass_start, 2))
    summary = {
        "passes": passes, "queries_per_pass": len(queries), "timings": len(timings),
        "p50_ms": percentile(timings, 50), "p95_ms": percentile(timings, 95),
        "mean_ms": round(statistics.mean(timings), 2), "max_ms": round(max(timings), 2),
        "pass_seconds": passes_s, "per_query_ms": per_query,
    }
    return summary, first_answers


def cold_start(index_dir: Path, queries: list[dict], trim_text: bool, runs: int, rule_path=DEFAULT_RULE_PATH) -> dict:
    """Wall time of fresh main.py search processes answering the first query."""
    seconds = []
    with tempfile.TemporaryDirectory() as folder:
        query_file = Path(folder) / "first_query.json"
        query_file.write_text(json.dumps(queries[:1]), encoding="utf-8")
        command = [sys.executable, str(REPO_ROOT / "main.py"), "search", "--index", str(index_dir), "--queries",
                   str(query_file), "--out", str(Path(folder) / "answers.json"), "--latency-rounds", "0",
                   "--reject-rule", str(Path(rule_path).resolve())]
        if not trim_text:
            command.append("--full-text-pass")
        for _ in range(runs):
            start = time.perf_counter()
            subprocess.run(command, cwd=REPO_ROOT, check=True, capture_output=True)
            seconds.append(round(time.perf_counter() - start, 2))
    return {"runs_s": seconds, "median_s": round(statistics.median(seconds), 2), "query": queries[0]["id"]}


def timed_build(videos: Path, out_dir: Path) -> dict:
    """Wall time of a fresh `main.py index` run with the default settings."""
    start = time.perf_counter()
    subprocess.run([sys.executable, str(REPO_ROOT / "main.py"), "index", "--videos", str(videos), "--out", str(out_dir)],
                   cwd=REPO_ROOT, check=True, capture_output=True)
    return {"wall_s": round(time.perf_counter() - start, 2), "index": str(out_dir)}


def environment(searcher) -> dict:
    import open_clip
    import torch

    return {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "open_clip": open_clip.__version__, "device": searcher.encoder.device}


def run(index_dir, queries_path, out_path, passes=3, cold_runs=2, trim_text=True, rule_path=DEFAULT_RULE_PATH,
        build_videos=None, build_out=None) -> dict:
    """Measure everything and write one JSON report."""
    if passes < 3:
        raise ValueError("Stage 4 asks for at least three warm passes")
    index_dir = Path(index_dir)
    queries = load_queries(queries_path)
    report = {"setup": "main.py default search", "text_pass": "trimmed" if trim_text else "full 77 tokens",
              "queries_file": str(queries_path),
              "queries_sha256": hashlib.sha256(Path(queries_path).read_bytes()).hexdigest(),
              "index": str(index_dir)}
    if build_videos:
        report["fresh_build"] = timed_build(Path(build_videos), Path(build_out))
        index_dir = Path(build_out)
        report["index"] = str(index_dir)
    searcher, checker, rule, evidence_dir = load_setup(index_dir, trim_text, Path(rule_path))
    report["environment"] = environment(searcher)
    report["frames"] = {"search_index": len(searcher.index.frames),
                        "evidence_index": None if checker is None else len(checker.index.frames),
                        "views_per_frame": {"search_index": int(searcher.index.embeddings.shape[1]),
                                            "evidence_index": None if checker is None else int(checker.index.embeddings.shape[1])}}
    builds = [manifest_build(index_dir)] + ([manifest_build(evidence_dir)] if evidence_dir else [])
    report["build_recorded"] = {"indexes": builds, "total_s": round(sum(item["total_s"] for item in builds), 2)}
    report["disk_bytes"] = folder_bytes(index_dir)
    report["warm"], answers = warm_latency(searcher, checker, rule, queries, passes)
    report["detector"] = None if searcher.detector is None else {**searcher.detector.describe(),
                                                                "min_detector": rule.min_detector}
    report["text_trim_check"] = {"search_model": searcher.encoder.trim_check,
                                 "evidence_model": None if checker is None else checker.encoder.trim_check}
    report["cold_start"] = cold_start(index_dir, queries, trim_text, cold_runs, rule_path)
    report["caching"] = ("Frame embeddings are loaded once and reused by every query. No text embeddings, scores "
                         "or answers are kept between queries or passes. OS file cache warm after the first cold run.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_path.with_name(out_path.stem + "_answers.json").write_text(json.dumps(answers, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure index size, build time, cold start and warm latency.")
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", required=True, help="JSON report path; answers go next to it as <name>_answers.json")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--cold-runs", type=int, default=2)
    parser.add_argument("--full-text-pass", action="store_true", help="Baseline: encode text over all 77 positions")
    parser.add_argument("--rule", default=str(DEFAULT_RULE_PATH))
    parser.add_argument("--build-videos", default=None, help="Also time a fresh index build from this folder")
    parser.add_argument("--build-out", default=None, help="Where the fresh index goes (required with --build-videos)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    if args.build_videos and not args.build_out:
        parser.error("--build-out is required with --build-videos")
    report = run(args.index, args.queries, args.out, args.passes, args.cold_runs, not args.full_text_pass, args.rule,
                 args.build_videos, args.build_out)
    warm, cold = report["warm"], report["cold_start"]
    print(f"text pass: {report['text_pass']}  trim check: {report['text_trim_check']}")
    print(f"frames: {report['frames']}")
    print(f"build (recorded): {report['build_recorded']['total_s']} s  disk: {report['disk_bytes'] / 1e6:.2f} MB")
    if "fresh_build" in report:
        print(f"fresh build: {report['fresh_build']['wall_s']} s")
    print(f"cold start: median {cold['median_s']} s over {cold['runs_s']}")
    print(f"warm: {warm['timings']} timings over {warm['passes']} passes  p50 {warm['p50_ms']} ms  "
          f"p95 {warm['p95_ms']} ms  mean {warm['mean_ms']} ms  max {warm['max_ms']} ms  passes {warm['pass_seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
