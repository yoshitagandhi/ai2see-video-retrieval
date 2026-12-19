"""Fast checks for sampling, preprocessing, index storage and the answer format.

A tiny synthetic video is written for each test run (each frame's brightness
encodes its frame number), and a fake encoder stands in for CLIP, so these
tests need no model download and finish in a few seconds.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from retrieval.contact_sheet import read_frames_at
from retrieval.encoder import letterbox
from retrieval.index_store import build_index, load_index, save_index
from retrieval.search import Searcher, load_queries, to_prompt
from retrieval.video import list_videos, sample_frames

FPS = 10
FRAMES = 30
BRIGHTNESS_STEP = 8


def write_test_video(path, frames: int = FRAMES, fps: int = FPS) -> None:
    """Write a small MJPG video whose frame i has grey level i * BRIGHTNESS_STEP."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    assert writer.isOpened(), "OpenCV could not create the test video"
    for index in range(frames):
        writer.write(np.full((48, 64, 3), index * BRIGHTNESS_STEP, np.uint8))
    writer.release()


class FakeEncoder:
    """Stands in for ClipEncoder: embeds a frame by its brightness."""

    model_name = "fake-model"
    pretrained = "fake-weights"

    def encode_images(self, images):
        level = np.array([image.mean() / 255.0 for image in images])
        vectors = np.stack([level, 1.0 - level, np.full_like(level, 0.1)], axis=1)
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)

    def encode_texts(self, texts):
        vectors = np.array([[1.0, 0.0, 0.1] if "bright" in text else [0.0, 1.0, 0.1] for text in texts])
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)

    def describe(self):
        return {"model_name": self.model_name, "pretrained": self.pretrained}


@pytest.fixture
def video_dir(tmp_path):
    folder = tmp_path / "videos"
    folder.mkdir()
    write_test_video(folder / "A.avi")
    write_test_video(folder / "B.avi")
    return folder


def test_sampling_keeps_exact_timestamps(video_dir):
    frames = list(sample_frames(video_dir / "A.avi", sample_fps=2.0))
    assert [f.frame_index for f in frames] == [0, 5, 10, 15, 20, 25]
    assert [f.time_s for f in frames] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    for frame in frames:
        assert abs(frame.image_rgb.mean() - frame.frame_index * BRIGHTNESS_STEP) < 4


def test_sampling_rejects_bad_rate(video_dir):
    with pytest.raises(ValueError):
        list(sample_frames(video_dir / "A.avi", sample_fps=0))


def test_list_videos_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_videos(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        list_videos(tmp_path)


def test_letterbox_keeps_the_whole_frame():
    frame = np.full((1080, 1920, 3), 200, np.uint8)
    boxed = letterbox(frame, 224, (123, 117, 104))
    assert boxed.shape == (224, 224, 3)
    content_rows = np.where((boxed == 200).all(axis=2).all(axis=1))[0]
    assert content_rows.min() == 49 and content_rows.max() == 174
    assert tuple(boxed[0, 0]) == (123, 117, 104)


def test_prompt_modes():
    assert to_prompt("Find the bus.", "raw") == "Find the bus."
    assert to_prompt("Find the bus.", "caption") == "a photo of the bus"
    assert to_prompt("Show me a red car", "caption") == "a photo of a red car"
    with pytest.raises(ValueError):
        to_prompt("x", "unknown")


def test_load_queries_checks_structure(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"id": "Q1"}]))
    with pytest.raises(ValueError):
        load_queries(bad)
    bad.write_text(json.dumps({"id": "Q1", "text": "x"}))
    with pytest.raises(ValueError):
        load_queries(bad)


def test_index_round_trip_and_answer_format(video_dir, tmp_path):
    encoder = FakeEncoder()
    index = build_index(video_dir, encoder, sample_fps=2.0, batch_size=4)
    assert index.embeddings.shape == (12, 3)
    save_index(index, tmp_path / "index")
    loaded = load_index(tmp_path / "index")
    assert np.array_equal(loaded.embeddings, index.embeddings)
    assert loaded.frames == index.frames
    assert loaded.manifest["frames_processed"] == 12

    queries = [{"id": "q-bright", "text": "a bright frame"}, {"id": "q-dark", "text": "a dark frame"}]
    answers, details = Searcher(loaded, encoder, prompt_mode="raw").search(queries)
    assert [a["id"] for a in answers] == ["q-bright", "q-dark"]
    for answer in answers:
        assert set(answer) == {"id", "status", "video_id", "time_s", "score"}
        assert answer["status"] == "FOUND"
    assert answers[0]["time_s"] == 2.5
    assert answers[1]["time_s"] == 0.0


def test_searcher_rejects_a_different_model(video_dir, tmp_path):
    index = build_index(video_dir, FakeEncoder(), sample_fps=1.0)

    class OtherEncoder(FakeEncoder):
        model_name = "another-model"

    with pytest.raises(ValueError):
        Searcher(index, OtherEncoder())


def test_contact_sheet_reads_the_reported_frame(video_dir):
    frames = read_frames_at(video_dir / "B.avi", {7, 20})
    assert abs(frames[7].mean() - 7 * BRIGHTNESS_STEP) < 4
    assert abs(frames[20].mean() - 20 * BRIGHTNESS_STEP) < 4
