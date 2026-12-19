"""Search a saved frame index with natural-language queries.

Each query is encoded with the same CLIP model that built the index (read from
the manifest). Its score against every frame is the cosine similarity of the
two unit vectors, so higher means a closer match. The single highest-scoring
frame across all videos is returned as the answer.

When the index holds several views per frame (the full frame plus tiles), the
view scores are pooled into one frame score:
  full  the full-frame view only (identical to an index without tiles)
  max   the best of all views
  mix   the mean of the full-frame score and the best tile score
  focus like mix, but tiles are scored against the query's target phrase only
        (the words before its first context marker such as "on" or "near"),
        so a large context object filling a tile cannot outscore a small target

The score is only a ranking score: it ranges from -1 to 1, is not a
probability, and is only comparable between frames for the same model and pooling.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
from pathlib import Path

import numpy as np

from retrieval.index_store import FrameIndex, load_index

logger = logging.getLogger(__name__)

PROMPT_MODES = ("raw", "caption", "ensemble")
TEMPLATES = (
    "a photo of {}",
    "a CCTV camera image of {}",
    "a surveillance video frame showing {}",
    "a security camera view of {}",
    "a blurry photo of {}",
)
POOLING_MODES = ("full", "max", "mix", "focus")
CONTEXT_MARKERS = (
    " on ", " near ", " next to ", " beside ", " between ", " behind ", " at the ",
    " in front of ", " to the left of ", " to the right of ", " under ",
)
LEADING_INSTRUCTION = re.compile(
    r"^\s*(please\s+)?(find|show|locate|search\s+for|look\s+for|identify|give)(\s+me)?\s+", re.IGNORECASE
)


def load_queries(path: str | Path) -> list[dict]:
    """Read a JSON array of {id, text} objects and check its structure."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Queries file must contain a JSON array")
    queries = []
    for position, item in enumerate(data):
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            raise ValueError(f"Query at position {position} needs 'id' and 'text'")
        queries.append({"id": str(item["id"]), "text": str(item["text"])})
    return queries


def to_prompt(text: str, mode: str) -> str:
    """Turn a query into the text given to CLIP.

    raw:     the query exactly as written.
    caption: drop a leading instruction such as "Find" or "Show me" and the
             final full stop, then prefix "a photo of", because CLIP was
             trained on image captions rather than commands.
    """
    if mode == "raw":
        return text
    if mode in ("caption", "ensemble"):
        description = LEADING_INSTRUCTION.sub("", text).strip().rstrip(".")
        return f"a photo of {description}" if description else text
    raise ValueError(f"Unknown prompt mode '{mode}', expected one of {PROMPT_MODES}")


def prompt_variants(text: str, mode: str) -> list[str]:
    """All the texts a query is encoded as.

    ensemble: the description in every template of TEMPLATES (camera-style
              captions); their embeddings are averaged, as in the CLIP paper's
              prompt ensembling. Other modes give one text.
    """
    if mode != "ensemble":
        return [to_prompt(text, mode)]
    description = LEADING_INSTRUCTION.sub("", text).strip().rstrip(".")
    if not description:
        return [text]
    return [template.format(description) for template in TEMPLATES]


def target_phrase(text: str) -> str:
    """The part of a query that names what to find, without its location context.

    "Find a camouflage-pattern backpack resting on a black bench." gives
    "a camouflage-pattern backpack resting". Queries without a context marker,
    or whose target would be a single word, are returned whole (minus any
    leading instruction and final full stop).
    """
    description = LEADING_INSTRUCTION.sub("", text).strip().rstrip(".")
    lowered = f" {description.lower()} "
    positions = [lowered.find(marker) for marker in CONTEXT_MARKERS]
    positions = [position for position in positions if position > 0]
    if not positions:
        return description
    target = description[:min(positions)].strip(" ,")
    return target if len(target.split()) >= 2 else description


TIME_CLAUSE = re.compile(r"\b(?:after|before|until|once)\b.*$", re.IGNORECASE)
PLACE_MARKERS = CONTEXT_MARKERS + (" in the ", " across ", " through ", " past ", " along ", " inside ")
ROUTE_MARGIN = 0.01
FALLBACK_GAP_S = 2.0


def split_place(text: str) -> tuple[str, str] | None:
    """Split a query into (target, place) at the first place marker, or None when there is no place.

    "Find a red bicycle parked beside the pink bench in the waiting room." gives
    ("a red bicycle parked", "the pink bench in the waiting room"). Markers that
    end in "the" keep it with the place, and a time clause ("after ...") is
    dropped from both parts. Used only for place routing.
    """
    description = LEADING_INSTRUCTION.sub("", text).strip().rstrip(".")
    padded = f" {description.lower()} "
    hits = [(padded.find(marker), marker) for marker in PLACE_MARKERS if padded.find(marker) > 0]
    if not hits:
        return None
    position, marker = min(hits)
    start = position - 1
    place_start = start + len(marker) - (4 if marker.endswith(" the ") else 0)
    target = TIME_CLAUSE.sub("", description[:start]).strip()
    place = TIME_CLAUSE.sub("", description[place_start:]).strip()
    if not target or not place:
        return None
    return target, place


class Searcher:
    """Scores queries against every frame of a loaded index."""

    def __init__(self, index: FrameIndex, encoder, prompt_mode: str = "raw", pooling: str = "full", routing: bool = False,
                 order: bool = True, order_condition: str = "contrast"):
        expected = (index.manifest["encoder"]["model_name"], index.manifest["encoder"]["pretrained"])
        actual = (encoder.model_name, encoder.pretrained)
        if expected != actual:
            raise ValueError(f"Index was built with {expected} but the encoder is {actual}")
        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"Unknown prompt mode '{prompt_mode}'")
        if pooling not in POOLING_MODES:
            raise ValueError(f"Unknown pooling '{pooling}', expected one of {POOLING_MODES}")
        self.index = index
        self.encoder = encoder
        self.prompt_mode = prompt_mode
        self.pooling = pooling
        self.routing = routing
        self.order = order
        self.order_condition = order_condition
        self.detector = None
        self.frames_dir = None

    def view_scores(self, texts: list[str]) -> np.ndarray:
        """Cosine similarity of every query with every view of every frame: (Q, N, V).

        With focus pooling, tile views (1 and up) are scored against the target
        phrase instead of the whole query; view 0 always uses the whole query.
        """
        if self.pooling != "focus" or self.index.embeddings.shape[1] == 1:
            return np.einsum("qd,nvd->qnv", self.text_vectors(texts), self.index.embeddings)
        vectors = self.text_vectors(list(texts) + [target_phrase(text) for text in texts])
        full = np.einsum("qd,nd->qn", vectors[:len(texts)], self.index.embeddings[:, 0, :])
        tiles = np.einsum("qd,nvd->qnv", vectors[len(texts):], self.index.embeddings[:, 1:, :])
        return np.concatenate([full[..., None], tiles], axis=-1)

    def text_vectors(self, texts: list[str]) -> np.ndarray:
        """One unit vector per text: its prompt variants encoded in one batch, averaged and renormalised."""
        variants = [prompt_variants(text, self.prompt_mode) for text in texts]
        flat = [prompt for group in variants for prompt in group]
        encoded = self.encoder.encode_texts(flat)
        vectors, start = [], 0
        for group in variants:
            mean = encoded[start:start + len(group)].mean(axis=0)
            vectors.append(mean / np.linalg.norm(mean))
            start += len(group)
        return np.array(vectors, dtype=np.float32)

    def pool(self, view_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Collapse (Q, N, V) view scores into (Q, N) frame scores and the view that decided each."""
        full = view_scores[..., 0]
        if self.pooling == "full" or view_scores.shape[-1] == 1:
            return full, np.zeros(full.shape, dtype=int)
        if self.pooling == "max":
            return view_scores.max(axis=-1), view_scores.argmax(axis=-1)
        tiles = view_scores[..., 1:]
        assert self.pooling in ("mix", "focus")
        return 0.5 * (full + tiles.max(axis=-1)), tiles.argmax(axis=-1) + 1

    def score(self, texts: list[str]) -> np.ndarray:
        """Return a (num_queries, num_frames) matrix of pooled frame scores."""
        return self.pool(self.view_scores(texts))[0]

    def route(self, texts: list[str], scores: np.ndarray) -> tuple[np.ndarray, list[dict | None]]:
        """Restrict each query that names a place to the video that looks most like that place.

        The place phrase is scored against every full frame; the video with the
        highest frame wins if it beats the next video by ROUTE_MARGIN, and the
        query's frame scores outside that video are set to -inf. conflict_gap is
        the best target-phrase score (best view) anywhere minus the best inside the
        place video: a large gap means the object is clearly elsewhere, not in
        the named place. Queries without a place, or with an unclear one, are
        left unchanged. The idea of checking the named place and rejecting when
        the object is stronger elsewhere follows another candidate's Stage 3
        (github.com/usaidm291/-semantic-video-retrieval); this code is our own.
        """
        infos: list[dict | None] = [None] * len(texts)
        splits = [split_place(text) for text in texts]
        asked = [i for i, split in enumerate(splits) if split]
        routed = scores.copy()
        if not asked:
            return routed, infos
        videos = np.array([frame["video_id"] for frame in self.index.frames])
        names = sorted(set(videos.tolist()))
        prompts = [to_prompt(splits[i][1], self.prompt_mode) for i in asked]
        prompts += [to_prompt(splits[i][0], self.prompt_mode) for i in asked]
        vectors = self.encoder.encode_texts(prompts)
        place_scores = vectors[:len(asked)] @ self.index.embeddings[:, 0, :].T
        target_scores = np.einsum("qd,nvd->qnv", vectors[len(asked):], self.index.embeddings).max(axis=-1)
        for k, i in enumerate(asked):
            per_video = {name: float(place_scores[k][videos == name].max()) for name in names}
            ranked = sorted(per_video, key=per_video.get, reverse=True)
            margin = per_video[ranked[0]] - per_video[ranked[1]] if len(ranked) > 1 else float("inf")
            info = {"target": splits[i][0], "place": splits[i][1], "place_video": ranked[0],
                    "place_margin": round(margin, 5), "routed": False, "conflict_gap": None}
            if margin >= ROUTE_MARGIN:
                inside = videos == ranked[0]
                routed[i] = np.where(inside, scores[i], -np.inf)
                info["routed"] = True
                info["conflict_gap"] = round(float(target_scores[k].max() - target_scores[k][inside].max()), 5)
            infos[i] = info
        return routed, infos

    def frame_record(self, row: int, score: float, view: int | None = None) -> dict:
        """Describe one index row as an answer-style record."""
        frame = self.index.frames[row]
        record = {"video_id": frame["video_id"], "time_s": frame["time_s"], "score": round(float(score), 4)}
        if view is not None:
            record["view"] = int(view)
        return record

    def search(self, queries: list[dict], top_k: int = 5, rule=None, evidence: "Searcher | None" = None) -> tuple[list[dict], list[dict]]:
        """Return the answers in input order, plus top-k details for analysis.

        With a rejection rule (retrieval.rejection.RejectionRule), each query's
        evidence signals are measured at its best frame and the answer becomes
        {"id", "status": "NOT_FOUND"} when the rule does not accept them. The word
        evidence can come from a second searcher over the same frames (for example
        a different CLIP model): this searcher picks the frame, the other one
        checks the words at that frame.

        With rule.fallback > 1, a frame that fails the checks is followed by the
        next-best distinct moments (up to rule.fallback in all); the first that
        passes is the answer, and NOT_FOUND is returned only when all fail.

        With order on, a query that names two moments ("X after Y", "Before Y,
        show X") is answered by retrieval.order.apply_order: the main event is
        searched only on the asked-for side of the condition event, and the word
        test checks the main event's words.
        """
        if not queries:
            return [], []
        texts = [query["text"] for query in queries]
        orders = [None] * len(queries)
        if self.order:
            from retrieval.order import parse_order

            orders = [parse_order(text) for text in texts]
        scores, views = self.pool(self.view_scores(texts))
        fuse = rule.fuse if rule is not None else 0.0
        if fuse > 0:
            if evidence is None:
                raise ValueError("The rule fuses two models' rankings but no evidence index was given")
            check_same_frames(self.index, evidence.index)
            scores = fuse_scores(scores, evidence.score(texts), fuse)
        places: list[dict | None] = [None] * len(queries)
        if self.routing:
            scores, places = self.route(texts, scores)
        answers, details = [], []
        for query, row_scores, row_views, place, order in zip(queries, scores, views, places, orders):
            check_text, order_report = query["text"], None
            if order is not None:
                from retrieval.order import apply_order

                restricted, order_report = apply_order(self, order, self.order_condition)
                if restricted is not None:
                    row_scores, row_views, check_text = restricted, np.zeros(len(restricted), dtype=int), order.main
            ranked = np.argsort(-row_scores, kind="stable")[:min(top_k, int(np.isfinite(row_scores).sum()))]
            best = self.frame_record(int(ranked[0]), row_scores[ranked[0]])
            found = None
            if rule is None:
                answers.append({"id": query["id"], "status": "FOUND", **best})
            else:
                tried = []
                for row in self.candidate_rows(row_scores, rule.fallback):
                    found = self.verify(row, row_scores, check_text, rule, evidence, place)
                    tried.append({**self.frame_record(row, row_scores[row]), "accepted": found["accepted"],
                                  "min_support": round(float(found["min_support"]), 5), "detector": found.get("detector")})
                    if found["accepted"]:
                        best = self.frame_record(row, row_scores[row])
                        break
                found["tried"] = tried
                if found["accepted"]:
                    answers.append({"id": query["id"], "status": "FOUND", **best})
                else:
                    answers.append({"id": query["id"], "status": "NOT_FOUND"})
            details.append({
                "id": query["id"],
                "text": query["text"],
                "prompt": to_prompt(query["text"], self.prompt_mode),
                "tile_prompt": to_prompt(target_phrase(query["text"]), self.prompt_mode) if self.pooling == "focus" else None,
                "top": [self.frame_record(int(row), row_scores[row], row_views[row]) for row in ranked],
                "place": place,
                "order": order_report,
                "evidence": found,
            })
        return answers, details

    def candidate_rows(self, row_scores: np.ndarray, count: int) -> list[int]:
        """The best frames to verify, in score order: up to `count` distinct moments.

        A frame closer than FALLBACK_GAP_S to an earlier candidate of the same
        video is skipped, so the candidates are different moments rather than
        neighbouring samples of the same one.
        """
        rows: list[int] = []
        for row in np.argsort(-row_scores, kind="stable"):
            if len(rows) >= max(1, count) or not np.isfinite(row_scores[row]):
                break
            frame = self.index.frames[int(row)]
            if any(self.index.frames[kept]["video_id"] == frame["video_id"]
                   and abs(float(self.index.frames[kept]["time_s"]) - float(frame["time_s"])) < FALLBACK_GAP_S
                   for kept in rows):
                continue
            rows.append(int(row))
        return rows

    def verify(self, row: int, row_scores: np.ndarray, text: str, rule, evidence, place) -> dict:
        """Word test, then (when the rule has one and the word test passes) the detector, at one frame."""
        from retrieval.rejection import evidence_features

        found = evidence_features(self, text, row_scores, evidence, rule.words, rule.neighbours, row=row)
        found["conflict_gap"] = place["conflict_gap"] if place else None
        found["accepted"] = rule.accepts(found)
        if found["accepted"] and rule.min_detector is not None and self.detector is not None:
            from retrieval.detect import detector_evidence
            from retrieval.frames_store import load_frame

            found.update(detector_evidence(self.detector, load_frame(self.frames_dir, row), text))
            found["accepted"] = rule.accepts(found)
        return found

    def measure_latency(self, queries: list[dict], rounds: int = 5) -> dict:
        """Warm query latency.

        After one warm-up call, every query is timed alone, `rounds` times over,
        and the median (p50) and 95th percentile (p95) are reported. The whole
        query list is also timed as one batch to show per-query throughput.
        """
        if not queries or rounds < 1:
            return {}
        self.search(queries[:1])
        timings_ms = []
        for _ in range(rounds):
            for query in queries:
                start = time.perf_counter()
                self.search([query], top_k=1)
                timings_ms.append(1000 * (time.perf_counter() - start))
        start = time.perf_counter()
        self.search(queries, top_k=1)
        batch_ms = 1000 * (time.perf_counter() - start)
        return {
            "queries_timed": len(timings_ms),
            "rounds": rounds,
            "p50_ms": round(float(np.percentile(timings_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(timings_ms, 95)), 2),
            "mean_ms": round(statistics.mean(timings_ms), 2),
            "max_ms": round(max(timings_ms), 2),
            "batch_ms_per_query": round(batch_ms / len(queries), 2),
            "note": "single query after warm-up: prompt, tokenise, text encoding, similarity over all frames, ranking",
        }


EVIDENCE_SUBFOLDER = "evidence"


def attach_detector(searcher: "Searcher", index_dir, rule) -> str:
    """Load the object detector when the rule uses it and the index stores its frames; return what happened."""
    if rule is None or rule.min_detector is None:
        return "not used by the rule"
    from retrieval.frames_store import has_frames

    if not has_frames(index_dir):
        logger.warning("The rule has a detector check but %s has no stored frames; the check is skipped "
                       "(rebuild with main.py index, or run python -m retrieval.frames_store)", index_dir)
        return "skipped: no stored frames"
    from retrieval.detect import DETECTOR_ID, ObjectDetector

    searcher.detector = ObjectDetector(rule.detector_model or DETECTOR_ID, crops=rule.detector_crops or "halves")
    searcher.frames_dir = Path(index_dir)
    return "on"


def default_evidence(index_dir) -> Path | None:
    """The evidence index saved inside a search index by main.py index, if there is one."""
    folder = Path(index_dir) / EVIDENCE_SUBFOLDER
    return folder if (folder / "manifest.json").exists() else None


def standardise(scores: np.ndarray) -> np.ndarray:
    """Per query, how far each frame's score stands above that query's mean, in standard deviations."""
    mean = scores.mean(axis=1, keepdims=True)
    spread = scores.std(axis=1, keepdims=True)
    return (scores - mean) / np.where(spread > 0, spread, 1.0)


def fuse_scores(first: np.ndarray, second: np.ndarray, weight: float) -> np.ndarray:
    """Combine two models' (queries, frames) scores after standardising each: (1 - weight) * first + weight * second."""
    if first.shape != second.shape:
        raise ValueError(f"Score shapes differ: {first.shape} and {second.shape}")
    return (1.0 - weight) * standardise(first) + weight * standardise(second)


def check_same_frames(first: FrameIndex, second: FrameIndex) -> None:
    """Raise unless two indexes hold the same frames in the same order."""
    keys_a = [(frame["video_id"], round(float(frame["time_s"]), 3)) for frame in first.frames]
    keys_b = [(frame["video_id"], round(float(frame["time_s"]), 3)) for frame in second.frames]
    if keys_a != keys_b:
        raise ValueError("The evidence index does not hold the same frames as the search index; "
                         "build both from the same videos with the same --fps")


def check_weights(manifest_encoder: dict, encoder) -> str:
    """Compare the weights revision recorded in the index with the one loaded now."""
    from retrieval.encoder import weights_identity

    expected = (manifest_encoder.get("weights") or {}).get("revision")
    current = weights_identity(encoder.weights_source).get("revision")
    if not expected or not current:
        return "unknown"
    if expected != current:
        logger.warning("Index was built with weights revision %s but %s is loaded now", expected, current)
        return "mismatch"
    return "match"


def run_search(
    index_dir, queries_path, out_path, details_path=None, prompt_mode: str = "raw",
    latency_rounds: int = 5, pooling: str = "full", rule_path=None, routing: bool = False,
    evidence_index=None, evidence_pooling: str = "focus", order: bool = True, order_condition: str = "contrast",
    trim_text: bool = True, detector: bool = True,
) -> list[dict]:
    """Load an index and queries, answer every query and write answers.json."""
    from retrieval.encoder import ClipEncoder

    index = load_index(index_dir)
    queries = load_queries(queries_path)

    start = time.perf_counter()
    encoder = ClipEncoder(index.manifest["encoder"]["model_name"], index.manifest["encoder"]["pretrained"], trim_text=trim_text)
    load_seconds = time.perf_counter() - start
    weights_check = check_weights(index.manifest["encoder"], encoder)

    rule = None
    if rule_path:
        from retrieval.rejection import RejectionRule

        rule = RejectionRule.load(rule_path)
        calibrated_with = json.loads(Path(rule_path).read_text(encoding="utf-8")).get("evidence_index")
        if bool(calibrated_with) != bool(evidence_index):
            logger.warning("Rejection rule was calibrated with evidence index %s but search uses %s",
                           calibrated_with, evidence_index)
        if (rule.prompt_mode, rule.pooling, rule.routing) != (prompt_mode, pooling, routing):
            logger.warning("Rejection rule was calibrated with %s/%s/routing=%s but search uses %s/%s/routing=%s",
                           rule.prompt_mode, rule.pooling, rule.routing, prompt_mode, pooling, routing)
    searcher = Searcher(index, encoder, prompt_mode, pooling, routing, order, order_condition)
    evidence = None
    if evidence_index and rule is not None:
        second = load_index(evidence_index)
        check_same_frames(index, second)
        second_encoder = ClipEncoder(second.manifest["encoder"]["model_name"], second.manifest["encoder"]["pretrained"],
                                     trim_text=trim_text)
        evidence = Searcher(second, second_encoder, prompt_mode, evidence_pooling)
    if rule is not None and not detector:
        rule.min_detector = None
    detector_status = attach_detector(searcher, index_dir, rule)
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    answers, details = searcher.search(queries, rule=rule, evidence=evidence)
    search_seconds = time.perf_counter() - start

    Path(out_path).write_text(json.dumps(answers, indent=2), encoding="utf-8")
    logger.info("Wrote %d answers to %s", len(answers), out_path)

    if details_path:
        report = {
            "prompt_mode": prompt_mode,
            "pooling": pooling,
            "views_per_frame": int(index.embeddings.shape[1]),
            "weights_check": weights_check,
            "model_load_s": round(load_seconds, 3),
            "routing": routing,
            "event_order": order,
            "order_condition": order_condition,
            "detector": {"status": detector_status,
                         "model": None if searcher.detector is None else searcher.detector.describe(),
                         "min_detector": None if rule is None else rule.min_detector},
            "text_trim": {"requested": trim_text, "search_model": encoder.trim_check,
                          "evidence_model": None if evidence is None else evidence.encoder.trim_check},
            "evidence_index": None if evidence is None else {"path": str(evidence_index), "pooling": evidence_pooling,
                                                             "model": evidence.encoder.model_name},
            "rejection_rule": None if rule is None else {"path": str(rule_path), "feature": rule.feature,
                                                         "threshold": rule.threshold, "words": rule.words,
                                                         "neighbours": rule.neighbours, "fuse": rule.fuse,
                                                         "max_conflict_gap": rule.max_conflict_gap},
            "search_all_queries_s": round(search_seconds, 3),
            "not_found": sum(answer["status"] == "NOT_FOUND" for answer in answers),
            "warm_query_latency": searcher.measure_latency(queries, latency_rounds),
            "frames_searched": len(index.frames),
            "view_note": "view 0 is the full frame; views 1 and up are tiles, row by row from the top left",
            "score_meaning": "cosine similarity between query and frame embeddings, -1 to 1, higher is better, not a probability",
            "queries": details,
        }
        Path(details_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Wrote search details to %s", details_path)
    return answers


def main() -> None:
    """Command-line check: answer a queries file against a saved index."""
    parser = argparse.ArgumentParser(description="Search a saved frame index.")
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--details", default=None, help="Optional JSON with top-5 frames and latency")
    parser.add_argument("--prompt-mode", choices=PROMPT_MODES, default="raw")
    parser.add_argument("--pooling", choices=POOLING_MODES, default="full")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    answers = run_search(args.index, args.queries, args.out, args.details, args.prompt_mode, pooling=args.pooling)
    for answer in answers:
        if answer["status"] == "FOUND":
            logger.info("%s -> %s at %.1f s (score %.4f)", answer["id"], answer["video_id"], answer["time_s"], answer["score"])
        else:
            logger.info("%s -> NOT_FOUND", answer["id"])


if __name__ == "__main__":
    main()
