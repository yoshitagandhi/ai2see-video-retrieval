"""Keep a small JPEG of every indexed frame, so answers can be checked at search time.

    python -m retrieval.frames_store --videos ../ai2see-videos/videos --index index_v2

main.py index writes these into INDEX/frames/ (unless --no-frames), one file per index row
(00000.jpg, 00001.jpg, ...), FRAME_WIDTH pixels wide (full HD keeps small objects
large enough for the detector; about 215 MB for the four one-minute clips). The object detector in
retrieval/detect.py reads them, so the search command never needs the original
videos. The frames are re-read from each video at the indexed timestamps with
the same decoder clock as the sampler (retrieval.contact_sheet.read_frames_at).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from retrieval.contact_sheet import read_frames_at
from retrieval.index_store import load_index
from retrieval.video import list_videos

logger = logging.getLogger(__name__)

FRAMES_SUBFOLDER = "frames"
FRAME_WIDTH = 1920
JPEG_QUALITY = 90


def frame_path(index_dir, row: int) -> Path:
    return Path(index_dir) / FRAMES_SUBFOLDER / f"{row:05d}.jpg"


def save_frames(videos_dir, frames: list[dict], index_dir, width: int = FRAME_WIDTH) -> dict:
    """Write one JPEG per index row; return how many were written and their total size."""
    folder = Path(index_dir) / FRAMES_SUBFOLDER
    folder.mkdir(parents=True, exist_ok=True)
    paths = {path.stem: path for path in list_videos(videos_dir)}
    rows_by_video: dict[str, list[int]] = {}
    for row, frame in enumerate(frames):
        rows_by_video.setdefault(frame["video_id"], []).append(row)
    written, total_bytes, missing = 0, 0, []
    for video_id, rows in rows_by_video.items():
        if video_id not in paths:
            raise FileNotFoundError(f"Video {video_id} is in the index but not in {videos_dir}")
        decoded = read_frames_at(paths[video_id], {frames[row]["time_s"] for row in rows})
        for row in rows:
            image = decoded.get(round(float(frames[row]["time_s"]), 3))
            if image is None:
                missing.append(row)
                continue
            height = round(image.shape[0] * width / image.shape[1])
            small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            path = frame_path(index_dir, row)
            cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            written += 1
            total_bytes += path.stat().st_size
    if missing:
        logger.warning("Could not re-read %d frames (rows %s...)", len(missing), missing[:5])
    return {"frames_written": written, "bytes": total_bytes, "missing_rows": missing, "width": width}


def load_frame(index_dir, row: int) -> np.ndarray | None:
    """The stored frame for one index row as RGB, or None when it was not saved."""
    path = frame_path(index_dir, row)
    if not path.exists():
        return None
    image = cv2.imread(str(path))
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def has_frames(index_dir) -> bool:
    return (Path(index_dir) / FRAMES_SUBFOLDER / "00000.jpg").exists()


def main() -> int:
    parser = argparse.ArgumentParser(description="Add stored frames to an existing index.")
    parser.add_argument("--videos", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--width", type=int, default=FRAME_WIDTH, help="Stored width in pixels (1920 keeps full HD)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    frames = load_index(args.index).frames
    result = save_frames(args.videos, frames, args.index, args.width)
    print(f"{result['frames_written']} frames written, {result['bytes'] / 1e6:.1f} MB, missing {len(result['missing_rows'])}")
    return 0 if not result["missing_rows"] else 1


if __name__ == "__main__":
    sys.exit(main())
