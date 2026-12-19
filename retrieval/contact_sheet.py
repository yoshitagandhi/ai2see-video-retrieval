"""Contact sheet of the best frame for every query.

Each answer's frame is re-read from the original video at frame index
round(time_s * fps). Because the sheet is cut from the MP4 itself, it doubles as
a check that the reported timestamps point at the frame that was scored.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import textwrap
from pathlib import Path

import cv2
import numpy as np

from retrieval.video import list_videos, probe_video

logger = logging.getLogger(__name__)

TILE_WIDTH = 640
CAPTION_HEIGHT = 72
TEXT_CHARS_PER_LINE = 62


def read_frames_at(path: str | Path, frame_indices: set[int]) -> dict[int, np.ndarray]:
    """Read the requested frames (BGR) by walking through the video once."""
    targets = set(frame_indices)
    frames: dict[int, np.ndarray] = {}
    if not targets:
        return frames
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise IOError(f"OpenCV could not open video: {path}")
    last_needed = max(targets)
    index = 0
    try:
        while index <= last_needed and capture.grab():
            if index in targets:
                ok, frame = capture.retrieve()
                if ok:
                    frames[index] = frame
            index += 1
    finally:
        capture.release()
    return frames


def _ascii(text: str) -> str:
    """OpenCV's built-in fonts only draw ASCII."""
    return text.encode("ascii", "replace").decode("ascii")


def make_tile(frame_bgr: np.ndarray | None, lines: list[str], tile_height: int) -> np.ndarray:
    """Draw a caption band above a resized frame (or a grey box when there is none)."""
    if frame_bgr is None:
        picture = np.full((tile_height, TILE_WIDTH, 3), 90, np.uint8)
    else:
        picture = cv2.resize(frame_bgr, (TILE_WIDTH, tile_height), interpolation=cv2.INTER_AREA)
    band = np.full((CAPTION_HEIGHT, TILE_WIDTH, 3), 25, np.uint8)
    for row, line in enumerate(lines[:3]):
        colour = (80, 220, 255) if row == 0 else (235, 235, 235)
        cv2.putText(band, _ascii(line), (10, 22 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    return np.vstack([band, picture])


def build_contact_sheet(videos_dir, answers: list[dict], query_text: dict[str, str] | None = None, columns: int = 3) -> np.ndarray:
    """Return one image with a captioned tile per answer, in answer order."""
    if not answers:
        raise ValueError("No answers to draw")
    query_text = query_text or {}
    paths = {path.stem: path for path in list_videos(videos_dir)}
    infos = {video_id: probe_video(path) for video_id, path in paths.items()}

    needed: dict[str, set[int]] = {}
    for answer in answers:
        video_id = answer.get("video_id")
        if answer.get("status") == "FOUND" and video_id in infos:
            needed.setdefault(video_id, set()).add(round(answer["time_s"] * infos[video_id].fps))
    frames = {video_id: read_frames_at(paths[video_id], indices) for video_id, indices in needed.items()}

    tile_height = round(TILE_WIDTH * 9 / 16)
    tiles = []
    for answer in answers:
        video_id = answer.get("video_id")
        frame = None
        if answer.get("status") == "FOUND" and video_id in infos:
            frame = frames[video_id].get(round(answer["time_s"] * infos[video_id].fps))
            header = f"{answer['id']}  {video_id}  t={answer['time_s']:.2f}s  score={answer.get('score', float('nan')):.4f}"
        else:
            header = f"{answer['id']}  {answer.get('status', 'NO ANSWER')}"
        if answer.get("status") == "FOUND" and frame is None:
            logger.warning("Could not read the frame for %s", answer["id"])
        text_lines = textwrap.wrap(query_text.get(answer["id"], ""), TEXT_CHARS_PER_LINE)
        if len(text_lines) > 2:
            text_lines = [text_lines[0], text_lines[1][: TEXT_CHARS_PER_LINE - 3] + "..."]
        tiles.append(make_tile(frame, [header, *text_lines], tile_height))

    rows = math.ceil(len(tiles) / columns)
    blank = np.full_like(tiles[0], 255)
    tiles += [blank] * (rows * columns - len(tiles))
    grid_rows = [np.hstack(tiles[row * columns:(row + 1) * columns]) for row in range(rows)]
    return np.vstack(grid_rows)


def main() -> None:
    """Command line: draw the contact sheet for an answers file."""
    parser = argparse.ArgumentParser(description="Contact sheet of the best frame per query.")
    parser.add_argument("--videos", required=True, help="Folder of video files named by video ID")
    parser.add_argument("--answers", required=True, help="answers.json written by main.py search")
    parser.add_argument("--queries", default=None, help="Optional queries.json to print the query text")
    parser.add_argument("--out", default="contact_sheet.jpg")
    parser.add_argument("--columns", type=int, default=3)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    query_text = {}
    if args.queries:
        query_text = {str(q["id"]): str(q["text"]) for q in json.loads(Path(args.queries).read_text(encoding="utf-8"))}
    sheet = build_contact_sheet(args.videos, answers, query_text, args.columns)
    if not cv2.imwrite(args.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise IOError(f"Could not write {args.out}")
    logger.info("Saved %s (%dx%d) with %d answers", args.out, sheet.shape[1], sheet.shape[0], len(answers))


if __name__ == "__main__":
    main()
