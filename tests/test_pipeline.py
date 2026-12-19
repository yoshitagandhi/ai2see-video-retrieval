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

from retrieval.check_answers import compare, score_file
from retrieval.contact_sheet import read_frames_at
from retrieval.encoder import letterbox, parse_tiles, tile_boxes, tile_overlap, to_square
from retrieval.evaluate import score_query, summarise
from retrieval.index_store import FrameIndex, build_index, load_index, save_index
from retrieval.order import condition_contrast, event_time, find_run, parse_order
from retrieval.rejection import RejectionRule, choose_gated, choose_threshold, content_words, evidence_features, neighbour_rows
from retrieval.search import TEMPLATES, Searcher, check_same_frames, fuse_scores, load_queries, prompt_variants, split_place, standardise, target_phrase, to_prompt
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

    def encode_frame_views(self, images):
        return self.encode_images(images)[:, None, :]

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
    assert index.embeddings.shape == (12, 1, 3)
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


def test_tiles_cover_the_frame_and_contain_small_objects():
    for width, height in ((1920, 1080), (1920, 1072)):
        boxes = tile_boxes(width, height, *parse_tiles("2x3"))
        assert len(boxes) == 6 and all(x + side <= width and y + side <= height for x, y, side in boxes)
        covered = np.zeros((height, width), bool)
        for x, y, side in boxes:
            covered[y:y + side, x:x + side] = True
        assert covered.all()
        overlap_x, overlap_y = tile_overlap(width, height, 2, 3)
        size = min(overlap_x, overlap_y)
        for left in range(0, width - size, 37):
            for top in range(0, height - size, 41):
                assert any(x <= left and left + size <= x + side and y <= top and top + size <= y + side
                           for x, y, side in boxes)
    assert tile_boxes(1920, 1080, 1, 1) == []
    with pytest.raises(ValueError):
        tile_boxes(1920, 1080, 2, 2)
    with pytest.raises(ValueError):
        parse_tiles("two-by-three")


class RedDetectorEncoder(FakeEncoder):
    """Embeds a view by whether red pixels cover more than 0.4% of it, like a detail CLIP needs enough pixels for."""

    def __init__(self, tiles: str):
        self.grid = parse_tiles(tiles)

    @staticmethod
    def embed(square):
        red = (square[..., 0] > 150) & (square[..., 1] < 100) & (square[..., 2] < 100)
        vector = np.array([1.0, 0.0, 0.1]) if red.mean() > 0.004 else np.array([0.0, 1.0, 0.1])
        return vector / np.linalg.norm(vector)

    def encode_frame_views(self, images):
        out = []
        for image in images:
            height, width = image.shape[:2]
            squares = [letterbox(image, 32, (0, 0, 0))]
            squares += [to_square(image[y:y + side, x:x + side], 32, "letterbox", (0, 0, 0))
                        for x, y, side in tile_boxes(width, height, *self.grid)]
            out.append([self.embed(square) for square in squares])
        return np.array(out, dtype=np.float32)

    def encode_texts(self, texts):
        return np.array([[1.0, 0.0, 0.1]] * len(texts), dtype=np.float32) / np.linalg.norm([1.0, 0.0, 0.1])


def test_small_object_is_found_through_a_tile_but_not_the_full_frame():
    """Miniature of the Q06 miss: the object is too small for the full view, a tile shows it."""
    empty = np.full((180, 320, 3), 128, np.uint8)
    with_object = empty.copy()
    with_object[100:110, 250:260] = (220, 30, 30)
    frames = [{"video_id": "A", "frame_index": 0, "time_s": 0.0}, {"video_id": "B", "frame_index": 0, "time_s": 0.0}]
    encoder = RedDetectorEncoder("2x3")
    embeddings = encoder.encode_frame_views([empty, with_object])
    assert embeddings.shape == (2, 7, 3)
    index = FrameIndex(embeddings, frames, {"encoder": {"model_name": encoder.model_name, "pretrained": encoder.pretrained}})
    query = [{"id": "q", "text": "a small red object"}]
    full_answer, _ = Searcher(index, encoder, "raw", pooling="full").search(query)
    max_answer, details = Searcher(index, encoder, "raw", pooling="max").search(query)
    assert full_answer[0]["video_id"] == "A"
    assert max_answer[0]["video_id"] == "B" and details[0]["top"][0]["view"] > 0


def test_pooling_rules_and_old_two_dimensional_indexes(tmp_path):
    view_scores = np.array([[[0.20, 0.10, 0.30], [0.25, 0.22, 0.21]]])
    index = FrameIndex(np.zeros((2, 3, 3), np.float32), [{}, {}], {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}})
    full, _ = Searcher(index, FakeEncoder(), pooling="full").pool(view_scores)
    best, views = Searcher(index, FakeEncoder(), pooling="max").pool(view_scores)
    mixed, _ = Searcher(index, FakeEncoder(), pooling="mix").pool(view_scores)
    assert full.tolist() == [[0.20, 0.25]]
    assert best.tolist() == [[0.30, 0.25]] and views.tolist() == [[2, 0]]
    assert mixed == pytest.approx(np.array([[0.25, 0.235]]))

    folder = tmp_path / "old_index"
    folder.mkdir()
    np.save(folder / "embeddings.npy", np.ones((2, 3), np.float32))
    (folder / "frames.json").write_text(json.dumps([{"video_id": "A", "time_s": 0.0}] * 2))
    (folder / "manifest.json").write_text(json.dumps({"format_version": 1, "encoder": {}}))
    assert load_index(folder).embeddings.shape == (2, 1, 3)


def test_target_phrase_drops_the_location_context():
    assert target_phrase("Find a camouflage-pattern backpack resting on a black bench.") == "a camouflage-pattern backpack resting"
    assert target_phrase("Find someone riding a bicycle between parked cars.") == "someone riding a bicycle"
    assert target_phrase("Show a large white bus passing through the foreground of a parking lot.") == (
        "a large white bus passing through the foreground of a parking lot")
    assert target_phrase("Find a dog on a mat.") == "a dog"
    assert target_phrase("Find cats on a sofa.") == "cats on a sofa"


def test_focus_pooling_scores_tiles_with_the_target_only():
    class PhraseEncoder(FakeEncoder):
        def encode_texts(self, texts):
            return np.array([[0.0, 1.0, 0.0] if "bench" in text else [1.0, 0.0, 0.0] for text in texts], np.float32)

    embeddings = np.array([
        [[0.0, 0.7, 0.7], [0.0, 1.0, 0.0]],
        [[0.0, 0.7, 0.7], [1.0, 0.0, 0.0]],
    ], np.float32)
    frames = [{"video_id": "bench_only", "frame_index": 0, "time_s": 0.0}, {"video_id": "with_bag", "frame_index": 0, "time_s": 0.0}]
    index = FrameIndex(embeddings, frames, {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}})
    query = [{"id": "q", "text": "Find a small bag resting on a black bench."}]
    mix_answer, _ = Searcher(index, PhraseEncoder(), "raw", pooling="mix").search(query)
    focus_answer, details = Searcher(index, PhraseEncoder(), "raw", pooling="focus").search(query)
    assert mix_answer[0]["video_id"] == "bench_only"
    assert focus_answer[0]["video_id"] == "with_bag"
    assert details[0]["tile_prompt"] == "a small bag resting"


class WordEncoder(FakeEncoder):
    """Embeds text as the sum of one direction per known word, so dropping a word moves the score."""

    WORDS = {"yellow": 0, "bus": 1, "white": 2}

    def encode_texts(self, texts):
        out = []
        for text in texts:
            vector = np.array([0.0, 0.0, 0.0, 0.1])
            for word in text.lower().replace(".", " ").split():
                if word in self.WORDS:
                    vector[self.WORDS[word]] += 1.0
            out.append(vector / np.linalg.norm(vector))
        return np.array(out, np.float32)


def test_leave_one_word_out_rejects_a_query_whose_colour_the_frame_contradicts():
    """A white bus supports "bus" but not "yellow": removing "yellow" raises the score, so the query is rejected."""
    white_bus = np.array([[[0.0, 1.0, 1.0, 0.0]]], np.float32) / np.sqrt(2)
    frames = [{"video_id": "V2", "frame_index": 0, "time_s": 15.0}]
    index = FrameIndex(white_bus, frames, {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}})
    rule = RejectionRule("min_support", 0.0, "raw", "full")
    queries = [{"id": "absent", "text": "Find a yellow bus."}, {"id": "present", "text": "Find a white bus."}]
    answers, details = Searcher(index, WordEncoder(), "raw", "full").search(queries, rule=rule)
    assert answers[0] == {"id": "absent", "status": "NOT_FOUND"}
    assert details[0]["evidence"]["weakest_word"] == "yellow" and details[0]["evidence"]["min_support"] < 0
    assert answers[1]["status"] == "FOUND" and answers[1]["time_s"] == 15.0
    assert min(details[1]["evidence"]["word_support"].values()) > 0
    assert content_words("Find a bright yellow school bus driving past the parked cars.") == [
        "bright", "yellow", "school", "bus", "driving", "parked", "cars"]


def test_threshold_choice_balances_kept_and_rejected():
    result = choose_threshold([0.30, 0.25, 0.10, -0.05, 0.12], [True, True, True, False, False])
    assert result["threshold"] == pytest.approx(0.185)
    assert (result["wanted_kept"], result["unwanted_rejected"]) == (2, 2)
    assert result["balanced_accuracy"] == pytest.approx(5 / 6, abs=1e-3)
    with pytest.raises(ValueError):
        choose_threshold([0.1, 0.2], [True, True])


def test_answer_groups_and_changes():
    labels = {"P": [{"video_id": "V1", "start_s": 0.0, "end_s": 5.0}], "A": []}
    before = score_file([{"id": "P", "status": "FOUND", "video_id": "V1", "time_s": 2.0, "score": 0.3},
                         {"id": "A", "status": "FOUND", "video_id": "V2", "time_s": 1.0, "score": 0.3}], labels)
    after = score_file([{"id": "P", "status": "NOT_FOUND"}, {"id": "A", "status": "NOT_FOUND"}], labels)
    assert before["per_query"] == {"P": "correct", "A": "false_match"}
    assert after["counts"]["correct_reject"] == 1 and after["counts"]["missed"] == 1
    changes = compare(before, after)
    assert changes["false_matches_rejected"] == ["A"] and changes["genuine_matches_lost"] == ["P"]


def test_place_split_and_time_clause():
    assert split_place("Find a red bicycle parked beside the pink bench in the waiting room.") == (
        "a red bicycle parked", "the pink bench in the waiting room")
    assert split_place("Show a cyclist riding across the wooden floor of the gym.") == (
        "a cyclist riding", "the wooden floor of the gym")
    assert split_place("Find a person in the locker-lined hallway wearing a hat.") == (
        "a person", "the locker-lined hallway wearing a hat")
    assert split_place("Find the indoor waiting area with several rows of benches.") is None
    assert "bicycle" not in content_words("Show a pedestrian walking left after the bus and bicycle are gone.")
    assert split_place("Show a pedestrian walking left across the foreground after the bus is gone.") == (
        "a pedestrian walking left", "the foreground")


def test_routing_searches_the_named_place_and_flags_an_object_seen_elsewhere():
    """Directions: 0 = gym, 1 = parking lot, 2 = bicycle. A bicycle is only in the parking lot."""

    class SceneEncoder(FakeEncoder):
        def encode_texts(self, texts):
            out = []
            for text in texts:
                vector = np.array([0.0, 0.0, 0.0, 0.05])
                vector[0] += "gym" in text
                vector[1] += "parking" in text
                vector[2] += "bicycle" in text or "cyclist" in text
                out.append(vector / np.linalg.norm(vector))
            return np.array(out, np.float32)

    gym = np.array([0.6, 0.0, 0.0, 0.8])
    lot_with_bike = np.array([0.0, 0.7, 0.7, 0.0])
    embeddings = np.array([[gym, gym], [lot_with_bike, lot_with_bike]], np.float32)
    frames = [{"video_id": "GYM", "frame_index": 0, "time_s": 0.0}, {"video_id": "LOT", "frame_index": 0, "time_s": 0.0}]
    index = FrameIndex(embeddings, frames, {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}})
    query = [{"id": "q", "text": "Show a cyclist riding across the floor of the gym."}]
    plain, _ = Searcher(index, SceneEncoder(), "raw", "full").search(query)
    routed, details = Searcher(index, SceneEncoder(), "raw", "full", routing=True).search(query)
    assert plain[0]["video_id"] == "LOT"
    assert routed[0]["video_id"] == "GYM" and details[0]["place"]["place_video"] == "GYM"
    assert details[0]["place"]["conflict_gap"] > 0.5
    rule = RejectionRule("top_score", -1.0, "raw", "full", True, 0.1)
    rejected, _ = Searcher(index, SceneEncoder(), "raw", "full", routing=True).search(query, rule=rule)
    assert rejected[0] == {"id": "q", "status": "NOT_FOUND"}


def test_a_second_model_can_check_the_words_at_the_chosen_frame():
    """One index picks the frame, a second index over the same frames runs the word test."""
    frames = [{"video_id": "V2", "frame_index": 0, "time_s": 0.0}, {"video_id": "V2", "frame_index": 15, "time_s": 0.5}]
    manifest = {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}}
    ranking = FrameIndex(np.array([[[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]], np.float32), frames, manifest)
    white_bus = np.array([[[0.0, 1.0, 1.0, 0.0]], [[0.0, 1.0, 1.0, 0.0]]], np.float32) / np.sqrt(2)
    checking = FrameIndex(white_bus, frames, manifest)
    rule = RejectionRule("min_support", 0.0, "raw", "full")
    picker = Searcher(ranking, FakeEncoder(), "raw", "full")
    checker = Searcher(checking, WordEncoder(), "raw", "full")
    answers, details = picker.search([{"id": "q", "text": "a bright yellow bus"}], rule=rule, evidence=checker)
    assert answers[0] == {"id": "q", "status": "NOT_FOUND"}
    assert details[0]["evidence"]["weakest_word"] == "yellow"
    shifted = FrameIndex(white_bus, [frames[1], frames[0]], manifest)
    with pytest.raises(ValueError):
        check_same_frames(ranking, shifted)


def test_target_words_leave_out_the_scenery():
    text = "Find a backpack with a camouflage print lying on a bench."
    assert "bench" in content_words(text, "all")
    assert content_words(text, "target") == ["backpack", "camouflage", "print", "lying"]
    with pytest.raises(ValueError):
        content_words(text, "nouns")


def test_word_test_can_average_the_neighbouring_frames():
    """Three frames of one clip: the middle one is a white bus, its neighbours a yellow bus."""
    frames = [{"video_id": "V2", "frame_index": i, "time_s": i * 0.5} for i in range(3)] + [
        {"video_id": "V3", "frame_index": 0, "time_s": 0.0}]
    yellow_bus = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2)
    white_bus = np.array([0.0, 1.0, 1.0, 0.0]) / np.sqrt(2)
    embeddings = np.array([[yellow_bus], [white_bus], [yellow_bus], [white_bus]], np.float32)
    index = FrameIndex(embeddings, frames, {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}})
    searcher = Searcher(index, WordEncoder(), "raw", "full")
    scores = np.array([0.1, 0.9, 0.1, 0.0])
    alone = evidence_features(searcher, "a yellow bus", scores, neighbours=0)
    averaged = evidence_features(searcher, "a yellow bus", scores, neighbours=1)
    assert alone["word_support"]["yellow"] < 0 < averaged["word_support"]["yellow"]
    assert neighbour_rows(frames, 2, 1) == [1, 2]


def test_prompt_ensemble_averages_the_templates():
    class CountingEncoder(FakeEncoder):
        def __init__(self):
            self.seen = []

        def encode_texts(self, texts):
            self.seen.extend(texts)
            return super().encode_texts(texts)

    index = FrameIndex(np.zeros((1, 1, 3), np.float32), [{"video_id": "V", "frame_index": 0, "time_s": 0.0}],
                       {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}})
    encoder = CountingEncoder()
    vectors = Searcher(index, encoder, "ensemble", "full").text_vectors(["Find a bright frame."])
    assert len(encoder.seen) == len(TEMPLATES) and encoder.seen[1] == "a CCTV camera image of a bright frame"
    assert vectors.shape == (1, 3) and np.isclose(np.linalg.norm(vectors[0]), 1.0)
    assert prompt_variants("Find a bright frame.", "caption") == ["a photo of a bright frame"]


def test_object_gate_rejects_when_the_object_does_not_stand_out():
    rule = RejectionRule("min_support", -1.0, "raw", "full", min_object_z=0.5)
    assert rule.accepts({"min_support": 0.0, "object_z": 1.2})
    assert not rule.accepts({"min_support": 0.0, "object_z": 0.1})
    rows = [{"min_support": 0.0, "object_z": z} for z in (2.0, 1.5, 0.2, 0.1)]
    chosen = choose_gated(rows, [True, True, False, False], "object_z", features=("min_support",))
    assert chosen["gate_limit"] is not None and 0.2 < chosen["gate_limit"] < 1.5
    assert chosen["balanced_accuracy"] == 1.0


def test_rule_can_be_saved_into_a_new_folder(tmp_path):
    path = tmp_path / "new_folder" / "rule.json"
    RejectionRule("min_support", -0.01, words="target", neighbours=1, min_object_z=0.3).save(path)
    loaded = RejectionRule.load(path)
    assert (loaded.words, loaded.neighbours, loaded.min_object_z) == ("target", 1, 0.3)


def test_fusion_picks_the_frame_both_models_like():
    first = np.array([[0.30, 0.29, 0.10, 0.10]])
    second = np.array([[0.10, 0.25, 0.26, 0.10]])
    fused = fuse_scores(first, second, 0.5)
    assert int(np.argmax(first)) == 0 and int(np.argmax(second)) == 2 and int(np.argmax(fused)) == 1
    assert np.allclose(fuse_scores(first, second, 0.0), standardise(first))
    with pytest.raises(ValueError):
        fuse_scores(first, second[:, :3], 0.5)


def test_calibration_can_take_whole_labelled_sets(tmp_path):
    from retrieval.calibrate import set_items

    queries = tmp_path / "q.json"
    queries.write_text(json.dumps([{"id": "A1", "text": "a bright frame"}, {"id": "A2", "text": "a dog"}]))
    truth = tmp_path / "t.json"
    truth.write_text(json.dumps({"queries": [{"id": "A1", "windows": [{"video_id": "V", "start_s": 0.0, "end_s": 1.0}]},
                                             {"id": "A2", "windows": []}]}))
    sets = tmp_path / "sets.json"
    sets.write_text(json.dumps({"sets": [{"name": "A", "queries": str(queries), "truth": str(truth)}]}))
    items = set_items(sets, ["A"])
    assert [(i["id"], i["present"]) for i in items] == [("A1", True), ("A2", False)]
    with pytest.raises(ValueError):
        set_items(sets, ["B"])


def test_order_queries_are_split_into_the_event_to_show_and_its_condition():
    before = parse_order("Show the bus crossing in front of the orange lift, before the cyclist appears.")
    assert (before.main, before.relation, before.kind) == ("the bus crossing in front of the orange lift", "before", "arrival")
    leading = parse_order("After bending down over a black bag, show the customer upright again at the snack table.")
    assert leading.main == "the customer upright again at the snack table"
    assert (leading.relation, leading.kind, leading.parts) == ("after", "action", ["a person bending down over a black bag"])
    there = parse_order("Show a person walking toward the drinks table after someone in light blue has arrived there.")
    assert there.parts == ["someone in light blue has arrived at the drinks table"] and there.kind == "arrival"
    gone = parse_order("Show a pedestrian walking left after the bus and bicycle are gone.")
    assert (gone.kind, gone.parts) == ("leaving", ["the bus", "bicycle"])
    assert parse_order("Once the cyclist has ridden off, find a person beside the red SUV.").relation == "after"
    assert parse_order("Find a person in a red top standing to the left of the chairs.") is None


def test_condition_run_spans_the_event_and_gives_the_right_moment():
    times = np.arange(0.0, 10.0, 0.5)
    scores = np.zeros(len(times))
    scores[(times >= 3.0) & (times <= 5.0)] = 1.0
    scores[times == 4.0] = 0.2
    run = find_run(times, scores)
    assert 2.5 <= run["start_s"] <= 3.0 and 5.0 <= run["end_s"] <= 5.5
    action = parse_order("Show a dog after a ball bounces.")
    assert event_time(action, [run]) == run["end_s"]
    arrival = parse_order("Show a dog after a cat arrives.")
    assert event_time(arrival, [run]) == run["start_s"]
    leaving = parse_order("Show a dog before the cat and the bird are gone.")
    later = {"start_s": 1.0, "end_s": 8.0, "peak_s": 2.0}
    assert event_time(leaving, [run, later]) == 8.0


def test_main_event_is_searched_on_the_asked_for_side_of_the_condition():
    """Two clips, ten frames each. In A a bus passes at 1-3 s and a cyclist rides at 6-8 s; in B the cyclist comes first."""

    class KeywordEncoder(FakeEncoder):
        def encode_texts(self, texts):
            out = []
            for text in texts:
                vector = np.array([0.0, 0.0, 0.3])
                vector[0] += "bus" in text
                vector[1] += "cyclist" in text
                out.append(vector / np.linalg.norm(vector))
            return np.array(out, np.float32)

    bus, cyclist, empty = np.array([1.0, 0.0, 0.2]), np.array([0.0, 1.0, 0.2]), np.array([0.0, 0.0, 1.0])
    layout = {"A": {1: bus, 2: bus, 3: bus, 6: cyclist, 7: cyclist, 8: cyclist},
              "B": {1: cyclist, 2: cyclist, 3: cyclist, 6: bus, 7: 0.9 * bus + 0.1 * empty, 8: bus}}
    frames, vectors = [], []
    for video, events in layout.items():
        for second in range(10):
            frames.append({"video_id": video, "frame_index": second, "time_s": float(second)})
            vector = events.get(second, empty)
            vectors.append([vector / np.linalg.norm(vector)])
    index = FrameIndex(np.array(vectors, np.float32), frames, {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}})
    searcher = Searcher(index, KeywordEncoder(), "raw", "full")
    answers, details = searcher.search([
        {"id": "before", "text": "Show the bus passing, before the cyclist appears."},
        {"id": "after", "text": "After the cyclist has ridden off, show the bus passing."},
    ])
    assert answers[0]["video_id"] == "A" and answers[0]["time_s"] < 6
    assert answers[1]["video_id"] == "B" and answers[1]["time_s"] > 3
    assert details[0]["order"]["applied"] and details[0]["order"]["chosen_video"] == "A"
    unordered, _ = Searcher(index, KeywordEncoder(), "raw", "full", order=False).search(
        [{"id": "q", "text": "Show the bus passing, before the cyclist appears."}])
    assert unordered[0]["status"] == "FOUND"


def test_condition_contrast_ignores_a_scene_that_always_looks_like_the_condition():
    """A clip that matches the condition a little in every frame rises less than one where the event happens."""
    always = np.full(20, 0.30)
    happens = np.full(20, 0.20)
    happens[10:14] = 0.32
    spread = 0.05
    assert condition_contrast(always, spread) == 0.0
    assert condition_contrast(happens, spread) > 1.5


def test_benchmark_times_every_query_in_every_pass(video_dir, tmp_path):
    """Three passes after a warm-up give three timings per query and the first pass's answers."""
    from retrieval.benchmark import folder_bytes, warm_latency

    index = build_index(video_dir, FakeEncoder(), sample_fps=5.0)
    save_index(index, tmp_path / "index")
    searcher = Searcher(load_index(tmp_path / "index"), FakeEncoder(), "raw", "full")
    queries = [{"id": "a", "text": "a bright frame"}, {"id": "b", "text": "a dark frame"}]
    summary, answers = warm_latency(searcher, None, None, queries, passes=3)
    assert summary["timings"] == 6 and all(len(times) == 3 for times in summary["per_query_ms"].values())
    assert summary["p50_ms"] <= summary["p95_ms"] <= summary["max_ms"]
    assert [answer["id"] for answer in answers] == ["a", "b"]
    assert folder_bytes(tmp_path / "index") > 0


def test_detector_phrases_name_the_objects_and_skip_places():
    from retrieval.detect import object_phrases

    assert object_phrases("Show a cyclist riding across the wooden floor of the gym.") == ["cyclist"]
    assert object_phrases("Find a person in the hallway wearing a bright yellow motorcycle helmet.") == [
        "person", "bright yellow motorcycle helmet"]
    assert object_phrases("Find the indoor waiting area with several rows of benches.") == []
    assert object_phrases("Show the long row of pale lockers along the hallway wall.") == ["pale lockers"]
    assert object_phrases("Find someone riding a bicycle between parked cars.") == ["person", "bicycle"]
    assert object_phrases("Show the small freestanding sign on a slim black pole.") == ["small freestanding sign"]


def test_stored_frames_match_the_index_rows(video_dir, tmp_path):
    from retrieval.frames_store import has_frames, load_frame, save_frames

    index = build_index(video_dir, FakeEncoder(), sample_fps=5.0)
    result = save_frames(video_dir, index.frames, tmp_path, width=32)
    assert result["frames_written"] == len(index.frames) and not result["missing_rows"]
    assert has_frames(tmp_path)
    first, last = load_frame(tmp_path, 0), load_frame(tmp_path, len(index.frames) - 1)
    assert first.shape[1] == 32 and first.mean() < last.mean()


def test_detector_check_turns_a_missing_object_into_not_found(tmp_path):
    """The word test accepts both answers; the detector finds the bicycle in only one frame."""
    import cv2

    from retrieval.calibrate_detector import choose_limit

    class FakeDetector:
        def phrase_scores(self, image_rgb, phrases):
            found = 0.6 if image_rgb.mean() > 100 else 0.02
            return {phrase: found for phrase in phrases}

    (tmp_path / "frames").mkdir()
    cv2.imwrite(str(tmp_path / "frames" / "00000.jpg"), np.full((20, 40, 3), 200, np.uint8))
    cv2.imwrite(str(tmp_path / "frames" / "00001.jpg"), np.full((20, 40, 3), 10, np.uint8))
    frames = [{"video_id": "LOT", "frame_index": 0, "time_s": 0.0}, {"video_id": "GYM", "frame_index": 0, "time_s": 0.0}]
    embeddings = np.array([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]], np.float32)
    index = FrameIndex(embeddings, frames, {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}})
    rule = RejectionRule("top_score", -1.0, "raw", "full", min_detector=0.3)
    searcher = Searcher(index, FakeEncoder(), "raw", "full")
    searcher.detector, searcher.frames_dir = FakeDetector(), tmp_path
    answers, details = searcher.search([{"id": "lot", "text": "a bright bicycle"}, {"id": "gym", "text": "a dark bicycle"}],
                                       rule=rule)
    assert answers[0]["status"] == "FOUND" and answers[1] == {"id": "gym", "status": "NOT_FOUND"}
    assert details[1]["evidence"]["detector_phrases"] == {"dark bicycle": 0.02}
    rows = [{"word_accepts": True, "detector": 0.6, "wanted": True}, {"word_accepts": True, "detector": 0.02, "wanted": False},
            {"word_accepts": False, "detector": 0.5, "wanted": False}]
    assert 0.02 < choose_limit(rows)["min_detector"] < 0.6


def test_detector_crops_cover_the_frame():
    from retrieval.detect import crops_of, resolve_detector

    frame = np.zeros((1080, 1920, 3), np.uint8)
    halves = crops_of(frame, "halves")
    tiles = crops_of(frame, "tiles")
    assert [crop.shape[:2] for crop in halves] == [(1080, 1080), (1080, 1080)]
    assert len(tiles) == 6 and all(crop.shape[0] == crop.shape[1] == 720 for crop in tiles)
    assert resolve_detector("owlv2-b16") == "google/owlv2-base-patch16-ensemble"
    assert resolve_detector("my/model") == "my/model"
    rule = RejectionRule("min_support", -0.01, min_detector=0.1, detector_model="m", detector_crops="tiles")
    assert not rule.accepts({"min_support": 0.0, "detector": 0.05}) and rule.accepts({"min_support": 0.0, "detector": 0.2})


def test_fallback_tries_the_next_distinct_moment_when_the_best_frame_fails(tmp_path):
    """The best frame fails the detector; the next moment 5 s later passes, a neighbour 0.5 s later is skipped."""
    import cv2

    class FakeDetector:
        def phrase_scores(self, image_rgb, phrases):
            return {phrase: (0.6 if image_rgb.mean() > 100 else 0.02) for phrase in phrases}

    (tmp_path / "frames").mkdir()
    for row, level in enumerate((10, 10, 200)):
        cv2.imwrite(str(tmp_path / "frames" / f"{row:05d}.jpg"), np.full((20, 40, 3), level, np.uint8))
    frames = [{"video_id": "A", "frame_index": i, "time_s": t} for i, t in enumerate((0.0, 0.5, 5.0))]
    vectors = np.array([[1.0, 0.0, 0.0], [0.99, 0.14, 0.0], [0.9, 0.43, 0.0]], np.float32)
    index = FrameIndex(vectors[:, None, :] / np.linalg.norm(vectors, axis=1)[:, None, None], frames,
                       {"encoder": {"model_name": "fake-model", "pretrained": "fake-weights"}})
    searcher = Searcher(index, FakeEncoder(), "raw", "full")
    searcher.detector, searcher.frames_dir = FakeDetector(), tmp_path
    query = [{"id": "q", "text": "a bright bicycle"}]
    single, _ = searcher.search(query, rule=RejectionRule("top_score", -1.0, "raw", "full", min_detector=0.3))
    assert single == [{"id": "q", "status": "NOT_FOUND"}]
    rule = RejectionRule("top_score", -1.0, "raw", "full", min_detector=0.3, fallback=3)
    answers, details = searcher.search(query, rule=rule)
    assert answers[0]["status"] == "FOUND" and answers[0]["time_s"] == 5.0
    assert [item["time_s"] for item in details[0]["evidence"]["tried"]] == [0.0, 5.0]
