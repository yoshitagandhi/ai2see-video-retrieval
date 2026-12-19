"""Fast checks for sampling, preprocessing, index storage and the answer format.

A tiny synthetic video is written for each test run (each frame's brightness
encodes its frame number), and a fake encoder stands in for CLIP, so these
tests need no model download and finish in a few seconds.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from retrieval.contact_sheet import read_frames_at
from retrieval.encoder import letterbox, to_square
from retrieval.evaluate import score_query, summarise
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
        return {"model_name": self.model_name, "pretrained": self.pretrained, "resize_mode": "letterbox"}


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
        assert frame.time_s == frame.index_time_s


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs the ffmpeg CLI")
def test_variable_frame_rate_follows_the_decoder_clock(tmp_path):
    """3 s at 10 fps then 3 s at 5 fps: frame_index / fps would drift by over a second."""
    path = tmp_path / "vfr.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=10:duration=6",
        "-vf", "setpts='if(lt(N,30),N/10,3+(N-30)/5)/TB'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ], check=True)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    true_times = [float(value.strip(",")) for value in probe.stdout.split() if value.strip(",")]
    frames = list(sample_frames(path, sample_fps=2.0))
    assert all(frame.clock == "decoder" for frame in frames)
    for frame in frames:
        assert abs(frame.time_s - true_times[frame.frame_index]) < 1e-3
    assert max(abs(frame.time_s - frame.index_time_s) for frame in frames) > 0.5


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


def test_resize_modes_keep_or_drop_the_edges():
    frame = np.full((90, 160, 3), 200, np.uint8)
    frame[:, :30] = 50
    assert to_square(frame, 32, "squash", (0, 0, 0)).shape == (32, 32, 3)
    assert (to_square(frame, 32, "letterbox", (0, 0, 0)) == 50).any()
    assert (to_square(frame, 32, "squash", (0, 0, 0)) == 50).any()
    assert not (to_square(frame, 32, "crop", (0, 0, 0)) == 50).any()
    with pytest.raises(ValueError):
        to_square(frame, 32, "stretch", (0, 0, 0))


def test_evaluation_rank_and_margin():
    frames = [{"video_id": "A", "time_s": t} for t in (0.0, 1.0, 2.0)] + [{"video_id": "B", "time_s": 0.0}]
    windows = [{"video_id": "A", "start_s": 1.0, "end_s": 2.0}]
    right = score_query(np.array([0.1, 0.3, 0.2, 0.25]), frames, windows)
    assert right["hit_at_1"] and right["correct_rank"] == 1 and right["margin"] == pytest.approx(0.05)
    wrong = score_query(np.array([0.1, 0.2, 0.15, 0.3]), frames, windows)
    assert not wrong["hit_at_1"] and wrong["correct_rank"] == 2 and wrong["margin"] == pytest.approx(-0.1)
    summary = summarise({"q1": right, "q2": wrong})
    assert summary["hit_at_1"] == 1 and summary["mrr"] == pytest.approx(0.75)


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
    frames = read_frames_at(video_dir / "B.avi", {0.7, 2.0})
    assert abs(frames[0.7].mean() - 7 * BRIGHTNESS_STEP) < 4
    assert abs(frames[2.0].mean() - 20 * BRIGHTNESS_STEP) < 4
