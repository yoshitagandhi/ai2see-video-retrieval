"""Build, save and load the frame index.

An index folder holds three files:
  embeddings.npy  float32 array of shape (N, V, D): V unit vectors per sampled frame,
                  view 0 the full frame and the rest tiles (V is 1 without tiles)
  frames.json     list of N records {video_id, frame_index, time_s}, same row order
  manifest.json   model identifiers, sampling settings, per-video facts and timings

Search only needs these files, so a second process can query the collection
without decoding any video again.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from retrieval.video import list_videos, probe_video, sample_frames

logger = logging.getLogger(__name__)

EMBEDDINGS_FILE = "embeddings.npy"
FRAMES_FILE = "frames.json"
MANIFEST_FILE = "manifest.json"
FORMAT_VERSION = 1


@dataclass
class FrameIndex:
    """Embeddings (N, V, D) and their frame records, kept in the same row order."""

    embeddings: np.ndarray
    frames: list[dict]
    manifest: dict


def build_index(videos_dir: str | Path, encoder, sample_fps: float = 2.0, batch_size: int = 16) -> FrameIndex:
    """Sample every video in a folder and encode the kept frames with CLIP."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    video_paths = list_videos(videos_dir)
    seen_ids: dict[str, Path] = {}
    for path in video_paths:
        if path.stem in seen_ids:
            raise ValueError(f"Two files share the video ID '{path.stem}': {seen_ids[path.stem].name}, {path.name}")
        seen_ids[path.stem] = path

    chunks: list[np.ndarray] = []
    frames: list[dict] = []
    videos_meta: list[dict] = []
    encode_seconds = 0.0
    start_total = time.perf_counter()

    for path in video_paths:
        info = probe_video(path)
        start_video = time.perf_counter()
        batch_images: list[np.ndarray] = []
        kept_before = len(frames)

        def flush() -> None:
            nonlocal encode_seconds
            if not batch_images:
                return
            start_encode = time.perf_counter()
            chunks.append(encoder.encode_frame_views(batch_images))
            encode_seconds += time.perf_counter() - start_encode
            batch_images.clear()

        clocks: set[str] = set()
        max_drift = 0.0
        for frame in sample_frames(path, sample_fps):
            frames.append({"video_id": frame.video_id, "frame_index": frame.frame_index, "time_s": frame.time_s})
            clocks.add(frame.clock)
            max_drift = max(max_drift, abs(frame.time_s - frame.index_time_s))
            batch_images.append(frame.image_rgb)
            if len(batch_images) == batch_size:
                flush()
        flush()
        if max_drift > 0.5 / info.fps:
            logger.warning(
                "%s: decoder time and frame_index / fps differ by up to %.3f s (variable frame rate?)",
                info.video_id, max_drift,
            )

        kept = len(frames) - kept_before
        videos_meta.append({
            "video_id": info.video_id,
            "file": path.name,
            "fps": info.fps,
            "frame_count": info.frame_count,
            "duration_s": round(info.duration_s, 3),
            "width": info.width,
            "height": info.height,
            "frames_indexed": kept,
            "timestamp_clock": "+".join(sorted(clocks)),
            "max_clock_difference_s": round(max_drift, 4),
        })
        logger.info("%s: indexed %d frames in %.2f s", info.video_id, kept, time.perf_counter() - start_video)

    total_seconds = time.perf_counter() - start_total
    embeddings = np.concatenate(chunks, axis=0).astype(np.float32)
    if embeddings.shape[0] != len(frames):
        raise RuntimeError(f"{embeddings.shape[0]} embeddings but {len(frames)} frame records")

    manifest = {
        "format_version": FORMAT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "encoder": encoder.describe(),
        "sampling": {
            "strategy": "uniform in time on the decoder clock, first frame of each slot",
            "sample_fps": sample_fps,
        },
        "batch_size": batch_size,
        "videos": videos_meta,
        "frames_processed": len(frames),
        "embedding_shape": list(embeddings.shape),
        "embedding_dtype": str(embeddings.dtype),
        "timing_s": {
            "indexing_total": round(total_seconds, 3),
            "clip_encoding": round(encode_seconds, 3),
            "decoding_and_preprocessing": round(total_seconds - encode_seconds, 3),
        },
    }
    return FrameIndex(embeddings, frames, manifest)


def save_index(index: FrameIndex, out_dir: str | Path) -> Path:
    """Write the index files and record their total size in the manifest."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / EMBEDDINGS_FILE, index.embeddings)
    (folder / FRAMES_FILE).write_text(json.dumps(index.frames), encoding="utf-8")

    data_bytes = (folder / EMBEDDINGS_FILE).stat().st_size + (folder / FRAMES_FILE).stat().st_size
    index.manifest["index_size_bytes"] = data_bytes
    index.manifest["index_size_note"] = "embeddings.npy + frames.json"
    (folder / MANIFEST_FILE).write_text(json.dumps(index.manifest, indent=2), encoding="utf-8")
    logger.info("Saved index to %s (%.1f KB)", folder, data_bytes / 1024)
    return folder


def load_index(index_dir: str | Path) -> FrameIndex:
    """Load an index folder written by save_index and check it is consistent."""
    folder = Path(index_dir)
    for name in (EMBEDDINGS_FILE, FRAMES_FILE, MANIFEST_FILE):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Index file missing: {folder / name}")
    embeddings = np.load(folder / EMBEDDINGS_FILE)
    frames = json.loads((folder / FRAMES_FILE).read_text(encoding="utf-8"))
    manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    if embeddings.ndim == 2:
        embeddings = embeddings[:, None, :]
    if embeddings.ndim != 3 or embeddings.shape[0] != len(frames):
        raise ValueError(f"Index is inconsistent: embeddings {embeddings.shape}, {len(frames)} frame records")
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported index format version: {manifest.get('format_version')}")
    return FrameIndex(embeddings.astype(np.float32, copy=False), frames, manifest)


def main() -> None:
    """Command-line check: build an index, save it, load it back and compare."""
    from retrieval.encoder import ClipEncoder

    parser = argparse.ArgumentParser(description="Build and save a frame index for a folder of videos.")
    parser.add_argument("--videos", required=True, help="Folder of video files")
    parser.add_argument("--out", required=True, help="Folder to write the index into")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--resize-mode", default="letterbox")
    parser.add_argument("--tiles", default="none")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    encoder = ClipEncoder(resize_mode=args.resize_mode, tiles=args.tiles)
    index = build_index(args.videos, encoder, args.fps, args.batch_size)
    save_index(index, args.out)

    reloaded = load_index(args.out)
    same = np.array_equal(reloaded.embeddings, index.embeddings) and reloaded.frames == index.frames
    logger.info("Reload check: %s", "identical" if same else "MISMATCH")
    logger.info("Frames processed: %d", reloaded.manifest["frames_processed"])
    logger.info("Timing: %s", reloaded.manifest["timing_s"])
    logger.info("Index size: %d bytes", reloaded.manifest["index_size_bytes"])


if __name__ == "__main__":
    main()
