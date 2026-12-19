"""Command-line entry point for the AI2SEE semantic video retrieval assessment.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

index  samples every video in the folder, encodes the frames with CLIP ViT-B/16
       (the search index) and with CLIP ViT-B/32 plus six tiles per frame (the
       evidence index, in OUT/evidence), and saves both to disk (see
       retrieval/index_store.py for the file layout).
search loads a saved index, picks every query's best frame with ViT-B/16, checks
       the query's words at that frame with ViT-B/32 and answers NOT_FOUND when
       the calibrated rejection rule (retrieval/rejection.py) finds a word the
       frame contradicts; writes a JSON array with one item per query, in input order.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from retrieval.search import EVIDENCE_SUBFOLDER, POOLING_MODES, PROMPT_MODES, default_evidence
from retrieval.rejection import DEFAULT_RULE_PATH

logger = logging.getLogger("main")


def build_one(args: argparse.Namespace, model: str, tiles: str, out_dir: Path) -> float:
    """Build and save one model's index; return the seconds it took, model load included."""
    from retrieval.encoder import ClipEncoder
    from retrieval.index_store import build_index, save_index

    start = time.perf_counter()
    encoder = ClipEncoder(model, args.pretrained, args.device, args.resize_mode, tiles)
    load_seconds = time.perf_counter() - start

    index = build_index(args.videos, encoder, args.fps, args.batch_size)
    index.manifest["timing_s"]["model_load"] = round(load_seconds, 3)
    save_index(index, out_dir)

    timing = index.manifest["timing_s"]
    logger.info(
        "%s: indexed %d frames from %d videos in %.2f s (model load %.2f s, CLIP %.2f s, decoding %.2f s)",
        model, index.manifest["frames_processed"], len(index.manifest["videos"]), timing["indexing_total"],
        load_seconds, timing["clip_encoding"], timing["decoding_and_preprocessing"],
    )
    return timing["indexing_total"] + load_seconds


def run_index(args: argparse.Namespace) -> None:
    """Build the search index and, unless --no-evidence, the evidence index in its evidence/ subfolder."""
    out_dir = Path(args.out)
    total = build_one(args, args.model, args.tiles, out_dir)
    if not args.no_evidence:
        total += build_one(args, args.evidence_model, args.evidence_tiles, out_dir / EVIDENCE_SUBFOLDER)
    if not args.no_frames:
        from retrieval.frames_store import save_frames
        from retrieval.index_store import load_index

        start = time.perf_counter()
        stored = save_frames(args.videos, load_index(out_dir).frames, out_dir, args.frame_width)
        seconds = time.perf_counter() - start
        total += seconds
        logger.info("Stored %d frames for the detector check (%.1f MB) in %.2f s",
                    stored["frames_written"], stored["bytes"] / 1e6, seconds)
    logger.info("Index ready in %s (%.2f s in total)", out_dir, total)


def run_query(args: argparse.Namespace) -> None:
    """Answer a queries file against a saved index."""
    from retrieval.search import run_search

    rule_path = None if args.no_reject else args.reject_rule
    evidence_index = args.evidence_index or (None if args.no_evidence else default_evidence(args.index))
    answers = run_search(
        args.index, args.queries, args.out, args.details, args.prompt_mode, args.latency_rounds, args.pooling, rule_path,
        routing=args.route, evidence_index=evidence_index, evidence_pooling=args.evidence_pooling,
        order=not args.no_order, order_condition=args.order_condition, trim_text=not args.full_text_pass,
        detector=not args.no_detector,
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
    index_cmd.add_argument("--model", default="ViT-B-16-quickgelu", help="open_clip model that ranks frames")
    index_cmd.add_argument("--pretrained", default="openai", help="open_clip pretrained weights tag")
    index_cmd.add_argument("--device", default=None, help="cpu or cuda; default picks cuda when available")
    index_cmd.add_argument("--resize-mode", default="letterbox", help="How frames are made square for CLIP: letterbox, squash or crop")
    index_cmd.add_argument("--tiles", default="none", help="Extra square tiles per frame as ROWSxCOLS, or none")
    index_cmd.add_argument("--evidence-model", default="ViT-B-32-quickgelu",
                           help="open_clip model that checks the query words for NOT_FOUND, saved in OUT/evidence")
    index_cmd.add_argument("--evidence-tiles", default="2x3", help="Tiles for the evidence model, or none")
    index_cmd.add_argument("--no-evidence", action="store_true", help="Build only the search index")
    index_cmd.add_argument("--no-frames", action="store_true",
                           help="Do not store the JPEG frames the detector check reads (search then skips that check)")
    index_cmd.add_argument("--frame-width", type=int, default=1920, help="Width of the stored frames in pixels")
    index_cmd.set_defaults(handler=run_index)

    search_cmd = commands.add_parser("search", help="Answer queries against a saved index")
    search_cmd.add_argument("--index", required=True, help="Folder written by the index command")
    search_cmd.add_argument("--queries", required=True, help="JSON array of {id, text}")
    search_cmd.add_argument("--out", required=True, help="Where to write the answers JSON")
    search_cmd.add_argument("--details", default=None, help="Optional JSON with top-5 frames and warm latency")
    search_cmd.add_argument("--prompt-mode", choices=PROMPT_MODES, default="caption", help="How query text is given to CLIP")
    search_cmd.add_argument("--latency-rounds", type=int, default=5, help="Times each query is re-run for the latency figures")
    search_cmd.add_argument("--pooling", choices=POOLING_MODES, default="full", help="How view scores become a frame score")
    search_cmd.add_argument("--reject-rule", default=str(DEFAULT_RULE_PATH),
                            help="Calibrated rejection rule JSON (written by python -m retrieval.calibrate)")
    search_cmd.add_argument("--no-reject", action="store_true", help="Always answer FOUND, as in Stages 1 and 2")
    search_cmd.add_argument("--evidence-index", default=None,
                            help="Index over the same frames whose model checks the query words for NOT_FOUND; "
                                 "default INDEX/evidence when it exists")
    search_cmd.add_argument("--no-evidence", action="store_true", help="Check the words with the search model itself")
    search_cmd.add_argument("--evidence-pooling", choices=POOLING_MODES, default="focus")
    search_cmd.add_argument("--route", action="store_true",
                            help="Experimental: restrict a query that names a place to the video that looks most like it "
                                 "(use with a rule calibrated with --route)")
    search_cmd.add_argument("--no-order", action="store_true",
                            help="Treat 'X after Y' queries as one description, as in Stages 1-3")
    search_cmd.add_argument("--order-condition", choices=("contrast", "peak"), default="contrast",
                            help="How the condition event rates a video for an order query (see retrieval/order.py)")
    search_cmd.add_argument("--no-detector", action="store_true",
                            help="Skip the OWLv2 object check (about 80 times faster, 18/24 instead of 19/24 here)")
    search_cmd.add_argument("--full-text-pass", action="store_true",
                            help="Encode text over all 77 token positions (the Stage 3 behaviour) instead of trimming")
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
