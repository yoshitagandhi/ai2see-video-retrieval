"""Frame sampling for video retrieval.

Videos are read sequentially with OpenCV. A frame is kept when it is the first
frame inside a new sampling slot of length 1 / sample_fps seconds. Timestamps
are computed as frame_index / fps, so time_s is measured from the start of the
supplied file and never drifts the way seeking-based extraction can.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


@dataclass(frozen=True)
class VideoInfo:
    """Basic properties of a video file as reported by OpenCV."""

    video_id: str
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        """Duration in seconds derived from the frame count and frame rate."""
        return self.frame_count / self.fps


@dataclass(frozen=True)
class SampledFrame:
    """One sampled frame and where it came from."""

    video_id: str
    frame_index: int
    time_s: float
    image_rgb: np.ndarray


def list_videos(videos_dir: str | Path) -> list[Path]:
    """Return the video files in a folder, sorted by name.

    The file name without its extension is used as the video ID.
    """
    folder = Path(videos_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Video folder not found: {folder}")
    videos = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(f"No video files ({', '.join(VIDEO_EXTENSIONS)}) in {folder}")
    return videos


def probe_video(path: str | Path) -> VideoInfo:
    """Read frame rate, frame count and resolution without decoding the video."""
    path = Path(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise IOError(f"OpenCV could not open video: {path}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if not fps or math.isnan(fps) or fps <= 0:
        raise ValueError(f"Invalid frame rate ({fps}) reported for {path}")
    return VideoInfo(path.stem, path, fps, frame_count, width, height)


def sample_frames(path: str | Path, sample_fps: float) -> Iterator[SampledFrame]:
    """Yield frames spaced 1 / sample_fps seconds apart, starting at time 0.

    Every frame is grabbed in order, but only the kept frames are decoded into
    images with retrieve(), which keeps sampling cheap and timestamps exact.
    """
    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than 0")
    info = probe_video(path)
    capture = cv2.VideoCapture(str(info.path))
    if not capture.isOpened():
        raise IOError(f"OpenCV could not open video: {info.path}")

    last_slot = -1
    frame_index = 0
    try:
        while capture.grab():
            time_s = frame_index / info.fps
            slot = math.floor(time_s * sample_fps + 1e-9)
            if slot > last_slot:
                ok, frame_bgr = capture.retrieve()
                if ok:
                    last_slot = slot
                    yield SampledFrame(
                        video_id=info.video_id,
                        frame_index=frame_index,
                        time_s=round(time_s, 3),
                        image_rgb=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                    )
                else:
                    logger.warning("Could not decode frame %d of %s", frame_index, info.path.name)
            frame_index += 1
    finally:
        capture.release()

    if frame_index != info.frame_count:
        logger.info(
            "%s: header says %d frames, %d were read", info.video_id, info.frame_count, frame_index
        )


def main() -> None:
    """Command-line check: sample one video and print what was kept."""
    parser = argparse.ArgumentParser(description="Sample frames from one video and report timestamps.")
    parser.add_argument("video", help="Path to a video file")
    parser.add_argument("--fps", type=float, default=2.0, help="Frames to keep per second")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    info = probe_video(args.video)
    logger.info(
        "%s: %dx%d, %.3f fps, %d frames, %.2f s",
        info.video_id, info.width, info.height, info.fps, info.frame_count, info.duration_s,
    )

    start = time.perf_counter()
    frames = [(f.frame_index, f.time_s, f.image_rgb.shape) for f in sample_frames(args.video, args.fps)]
    elapsed = time.perf_counter() - start

    logger.info("Kept %d frames at %.2f fps in %.2f s", len(frames), args.fps, elapsed)
    logger.info("First three (frame, time_s, shape): %s", frames[:3])
    logger.info("Last three (frame, time_s, shape): %s", frames[-3:])


if __name__ == "__main__":
    main()
