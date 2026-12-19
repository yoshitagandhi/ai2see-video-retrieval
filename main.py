"""Command-line entry point for the AI2SEE semantic video retrieval assessment.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

index  samples every video in the folder, encodes the frames with CLIP and saves
       the index to disk (see retrieval/index_store.py for the file layout).
search loads a saved index, answers every query with its single best frame, or
       NOT_FOUND when the calibrated rejection rule (retrieval/rejection.py)
       finds no supporting evidence, and writes a JSON array with one item per
       query, in input order.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from retrieval.search import POOLING_MODES, PROMPT_MODES
from retrieval.rejection import DEFAULT_RULE_PATH

logger = logging.getLogger("main")


def run_index(args: argparse.Namespace) -> None:
    """Build and save the frame index."""
    from retrieval.encoder import ClipEncoder
    from retrieval.index_store import build_index, save_index

    start = time.perf_counter()
    encoder = ClipEncoder(args.model, args.pretrained, args.device, args.resize_mode, args.tiles)
    load_seconds = time.perf_counter() - start

    index = build_index(args.videos, encoder, args.fps, args.batch_size)
    index.manifest["timing_s"]["model_load"] = round(load_seconds, 3)
    save_index(index, args.out)

    timing = index.manifest["timing_s"]
    logger.info(
        "Indexed %d frames from %d videos in %.2f s (model load %.2f s, CLIP %.2f s, decoding %.2f s)",
        index.manifest["frames_processed"], len(index.manifest["videos"]), timing["indexing_total"],
        load_seconds, timing["clip_encoding"], timing["decoding_and_preprocessing"],
    )


def run_query(args: argparse.Namespace) -> None:
    """Answer a queries file against a saved index."""
    from retrieval.search import run_search

    rule_path = None if args.no_reject else args.reject_rule
    answers = run_search(
        args.index, args.queries, args.out, args.details, args.prompt_mode, args.latency_rounds, args.pooling, rule_path,
        routing=args.route,
    )
    for answer in answers:
        if answer["status"] == "FOUND":
            logger.info("%s -> %s at %.1f s (score %.4f)", answer["id"], answer["video_id"], answer["time_s"], answer["score"])
        else:
            logger.info("%s -> NOT_FOUND", answer["id"])


def build_parser() -> argparse.ArgumentParser:
    """Define the index and search sub-commands."""
    parser = argparse.ArgumentParser(description="Semantic retrieval over a folder of videos.")
    commands = parser.add_subparsers(dest="command", required=True)

    index_cmd = commands.add_parser("index", help="Sample and encode every video once, then save the index")
    index_cmd.add_argument("--videos", required=True, help="Folder of video files named by video ID")
    index_cmd.add_argument("--out", required=True, help="Folder to write the index into")
    index_cmd.add_argument("--fps", type=float, default=2.0, help="Frames sampled per second of video")
    index_cmd.add_argument("--batch-size", type=int, default=16, help="Frames per CLIP forward pass")
    index_cmd.add_argument("--model", default="ViT-B-32-quickgelu", help="open_clip model name")
    index_cmd.add_argument("--pretrained", default="openai", help="open_clip pretrained weights tag")
    index_cmd.add_argument("--device", default=None, help="cpu or cuda; default picks cuda when available")
    index_cmd.add_argument("--resize-mode", default="letterbox", help="How frames are made square for CLIP: letterbox, squash or crop")
    index_cmd.add_argument("--tiles", default="2x3", help="Extra square tiles per frame as ROWSxCOLS, or none")
    index_cmd.set_defaults(handler=run_index)

    search_cmd = commands.add_parser("search", help="Answer queries against a saved index")
    search_cmd.add_argument("--index", required=True, help="Folder written by the index command")
    search_cmd.add_argument("--queries", required=True, help="JSON array of {id, text}")
    search_cmd.add_argument("--out", required=True, help="Where to write the answers JSON")
    search_cmd.add_argument("--details", default=None, help="Optional JSON with top-5 frames and warm latency")
    search_cmd.add_argument("--prompt-mode", choices=PROMPT_MODES, default="caption", help="How query text is given to CLIP")
    search_cmd.add_argument("--latency-rounds", type=int, default=5, help="Times each query is re-run for the latency figures")
    search_cmd.add_argument("--pooling", choices=POOLING_MODES, default="focus", help="How view scores become a frame score")
    search_cmd.add_argument("--reject-rule", default=str(DEFAULT_RULE_PATH),
                            help="Calibrated rejection rule JSON (written by python -m retrieval.calibrate)")
    search_cmd.add_argument("--no-reject", action="store_true", help="Always answer FOUND, as in Stages 1 and 2")
    search_cmd.add_argument("--route", action="store_true",
                            help="Experimental: restrict a query that names a place to the video that looks most like it "
                                 "(use with a rule calibrated with --route)")
    search_cmd.set_defaults(handler=run_query)
    return parser


def main() -> int:
    """Parse arguments, run the chosen command and return an exit code."""
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        args.handler(args)
    except (FileNotFoundError, ValueError, IOError, RuntimeError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
