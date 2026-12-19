"""Decide when a query has no matching evidence and should return NOT_FOUND.

For each query the best frame is found as usual, then three evidence signals
are computed:
  top_score    the best frame's pooled cosine score
  peak_z       how far the best frame stands above all frames for this query,
               in standard deviations
  min_support  leave-one-word-out evidence: each content word of the query is
               removed in turn and the best frame is scored again. support(word)
               = score(full query) - score(query without the word). A word the
               frame shows lowers the score when removed (positive support); a
               word the frame contradicts raises it (negative support). The
               weakest word decides: a white bus does not support "yellow", and a
               hallway with no helmet does not support "helmet".
  mean_support the average support over all content words, a steadier but
               less pointed version of the same test

A rule is one signal and a threshold, chosen on a separate calibration set by
retrieval/calibrate.py and stored as JSON. A query is answered FOUND only when
its signal is at least the threshold.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retrieval.index_store import FrameIndex
from retrieval.search import LEADING_INSTRUCTION, TIME_CLAUSE, Searcher, target_phrase

logger = logging.getLogger(__name__)

FEATURES = ("top_score", "peak_z", "min_support", "mean_support")
STOPWORDS = {
    "a", "an", "the", "of", "on", "in", "at", "to", "and", "or", "with", "near", "beside", "next",
    "across", "behind", "between", "from", "toward", "towards", "as", "by", "into", "onto", "over",
    "under", "its", "their", "his", "her", "is", "are", "be", "that", "this", "some", "someone",
    "show", "find", "locate", "while", "after", "before", "who", "which", "past", "through", "up",
    "again", "still", "then", "now", "already",
}


WORD_SETS = ("all", "target")


def content_words(text: str, words: str = "all") -> list[str]:
    """Words of the query that name things or properties, in order, without repeats.

    Words in a time clause ("after the bus and bicycle are gone") are left out:
    they describe another moment, so the answer frame need not show them. With
    words="target" only the target phrase is used (the words before "on",
    "near", "beside" and similar), so scenery words such as "bench" or "table"
    cannot reject an answer on their own.
    """
    if words not in WORD_SETS:
        raise ValueError(f"Unknown word set '{words}', expected one of {WORD_SETS}")
    source = target_phrase(text) if words == "target" else text
    description = TIME_CLAUSE.sub("", LEADING_INSTRUCTION.sub("", source)).strip().rstrip(".")
    words = []
    for token in re.findall(r"[A-Za-z][A-Za-z'-]*", description):
        lowered = token.lower()
        if lowered not in STOPWORDS and len(lowered) > 1 and lowered not in words:
            words.append(lowered)
    return words


def drop_word(text: str, word: str) -> str:
    """The query with every occurrence of one word removed."""
    without = re.sub(rf"(?i)\b{re.escape(word)}\b", " ", text)
    return re.sub(r"\s+", " ", without).replace(" ,", ",").replace(" .", ".").strip()


DEFAULT_RULE_PATH = Path(__file__).with_name("rejection_rule.json")


@dataclass
class RejectionRule:
    """Answer NOT_FOUND when feature < threshold.

    prompt_mode and pooling record the search settings the threshold was
    calibrated with, because the scores move when either changes.
    """

    feature: str
    threshold: float
    prompt_mode: str = "caption"
    pooling: str = "focus"
    routing: bool = False
    max_conflict_gap: float | None = None
    words: str = "all"
    neighbours: int = 0
    min_object_z: float | None = None
    fuse: float = 0.0
    min_detector: float | None = None
    detector_model: str | None = None
    detector_crops: str | None = None
    fallback: int = 1

    def accepts(self, features: dict) -> bool:
        """Reject when the object is clearly stronger outside the named place, or when the signal is too low."""
        gap = features.get("conflict_gap")
        if self.max_conflict_gap is not None and gap is not None and gap > self.max_conflict_gap:
            return False
        object_z = features.get("object_z")
        if self.min_object_z is not None and object_z is not None and object_z < self.min_object_z:
            return False
        detector = features.get("detector")
        if self.min_detector is not None and detector is not None and detector < self.min_detector:
            return False
        return features[self.feature] >= self.threshold

    @classmethod
    def load(cls, path: str | Path) -> "RejectionRule":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No rejection rule at {path}; run python -m retrieval.calibrate first, or pass --no-reject")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["feature"] not in FEATURES:
            raise ValueError(f"Unknown rejection feature '{data['feature']}'")
        gap = data.get("max_conflict_gap")
        return cls(data["feature"], float(data["threshold"]), data.get("prompt_mode", "caption"), data.get("pooling", "focus"),
                   bool(data.get("routing", False)), None if gap is None else float(gap), data.get("words", "all"),
                   int(data.get("neighbours", 0)),
                   None if data.get("min_object_z") is None else float(data["min_object_z"]),
                   float(data.get("fuse", 0.0)),
                   None if data.get("min_detector") is None else float(data["min_detector"]),
                   data.get("detector_model"), data.get("detector_crops"), int(data.get("fallback", 1)))

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        payload = {"feature": self.feature, "threshold": self.threshold, "words": self.words, "neighbours": self.neighbours,
                   "min_object_z": self.min_object_z, "fuse": self.fuse, "min_detector": self.min_detector,
                   "detector_model": self.detector_model, "detector_crops": self.detector_crops, "fallback": self.fallback,
                   "max_conflict_gap": self.max_conflict_gap,
                   "prompt_mode": self.prompt_mode, "pooling": self.pooling, "routing": self.routing, **(extra or {})}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def neighbour_rows(frames: list[dict], row: int, neighbours: int) -> list[int]:
    """The row plus up to `neighbours` rows on each side that belong to the same video."""
    video = frames[row]["video_id"]
    low, high = max(0, row - neighbours), min(len(frames) - 1, row + neighbours)
    return [r for r in range(low, high + 1) if frames[r]["video_id"] == video]


def object_standout(checker: Searcher, text: str, rows: list[int]) -> float:
    """How far the object alone stands out at the chosen frames, in standard deviations.

    The target phrase without its scenery ("a motorcycle parked" for "a
    motorcycle parked between the cars") is scored on every frame; the result
    is its mean over `rows` minus its mean over all frames, divided by its
    spread. A frame picked only because the scenery matched shows the object no
    more than any other frame does, so the value is near zero or below.
    """
    target = TIME_CLAUSE.sub("", target_phrase(text)).strip()
    if not target:
        return 0.0
    scores = checker.score([target])[0]
    spread = float(scores.std())
    if spread == 0:
        return 0.0
    return round(float((scores[rows].mean() - scores.mean()) / spread), 4)


def evidence_features(searcher: Searcher, text: str, scores: np.ndarray, checker: Searcher | None = None,
                      words: str = "all", neighbours: int = 0, row: int | None = None) -> dict:
    """Signals for one query, given its pooled scores over every frame.

    top_score and peak_z come from the scores that chose the frame; the
    leave-one-word-out test runs on checker (default: the same searcher), which
    must index the same frames in the same order. With neighbours > 0 the word
    test scores the chosen frame and that many sampled frames on each side (same
    video) and averages them, so one unusual frame does not decide alone.
    """
    checker = checker or searcher
    best_row = int(np.argmax(scores)) if row is None else int(row)
    rows = neighbour_rows(checker.index.frames, best_row, neighbours)
    finite = scores[np.isfinite(scores)]
    spread = float(finite.std())
    features = {
        "top_score": float(scores[best_row]),
        "peak_z": float((scores[best_row] - finite.mean()) / spread) if spread > 0 else 0.0,
        "min_support": 0.0,
        "mean_support": 0.0,
        "object_z": object_standout(checker, text, rows),
        "weakest_word": None,
        "word_support": {},
    }
    words = content_words(text, words)
    if not words:
        return features
    nearby = FrameIndex(checker.index.embeddings[rows], [checker.index.frames[r] for r in rows], checker.index.manifest)
    probe = Searcher(nearby, checker.encoder, checker.prompt_mode, checker.pooling)
    frame_scores = probe.score([text] + [drop_word(text, word) for word in words]).mean(axis=1)
    support = {word: round(float(frame_scores[0] - value), 5) for word, value in zip(words, frame_scores[1:])}
    weakest = min(support, key=support.get)
    features.update(min_support=support[weakest], mean_support=round(float(np.mean(list(support.values()))), 5),
                    weakest_word=weakest, word_support=support)
    return features


def choose_threshold(values: list[float], wanted: list[bool]) -> dict:
    """Pick the threshold on one signal that best separates answers to keep from answers to reject.

    wanted is True where the answer should be kept (the query's evidence is
    there and the top frame shows it). Every midpoint between neighbouring
    calibration values is tried (plus one below the lowest, which accepts
    everything). The score is balanced accuracy, the mean of the share of
    wanted answers kept and the share of unwanted answers rejected, so a rule
    cannot look good by rejecting everything. Ties go to the
    threshold furthest from any calibration value (the widest gap), measured in
    standard deviations of the signal so different signals can be compared.
    """
    values_array = np.asarray(values, dtype=float)
    present_array = np.asarray(wanted, dtype=bool)
    if present_array.all() or not present_array.any():
        raise ValueError("Calibration needs answers both to keep and to reject")
    ordered = np.unique(values_array)
    candidates = [ordered[0] - 1e-6] + [(a + b) / 2 for a, b in zip(ordered[:-1], ordered[1:])]
    spread = float(values_array.std()) or 1.0
    best = None
    for threshold in candidates:
        accept = values_array >= threshold
        kept = float(accept[present_array].mean())
        rejected = float((~accept[~present_array]).mean())
        gap = float(np.abs(values_array - threshold).min()) / spread
        candidate = {"threshold": round(float(threshold), 5), "balanced_accuracy": round((kept + rejected) / 2, 4),
                     "wanted_kept": int(accept[present_array].sum()), "unwanted_rejected": int((~accept[~present_array]).sum()),
                     "gap_in_std": round(gap, 4)}
        if best is None or (candidate["balanced_accuracy"], candidate["gap_in_std"]) > (best["balanced_accuracy"], best["gap_in_std"]):
            best = candidate
    return best


def choose_rule(rows: list[dict], wanted: list[bool]) -> dict:
    """Choose a signal threshold together with a place-conflict limit.

    For each signal and each candidate conflict limit (none, or a midpoint
    between the conflict gaps of routed calibration items), the best signal
    threshold is found with choose_threshold on the items the conflict limit
    did not already reject; the combination with the best balanced accuracy
    over all items wins (ties: widest gap).
    """
    wanted_array = np.asarray(wanted, dtype=bool)
    gaps = sorted({row["conflict_gap"] for row in rows if row.get("conflict_gap") is not None})
    limits = [None] + [(a + b) / 2 for a, b in zip(gaps[:-1], gaps[1:])]
    best = None
    for limit in limits:
        conflict = np.array([limit is not None and row.get("conflict_gap") is not None and row["conflict_gap"] > limit
                             for row in rows])
        for name in FEATURES:
            values = np.array([row[name] for row in rows], dtype=float)
            free = ~conflict
            if wanted_array[free].all() or not wanted_array[free].any():
                continue
            fitted = choose_threshold(values[free].tolist(), wanted_array[free].tolist())
            accept = free & (values >= fitted["threshold"])
            kept = float(accept[wanted_array].mean())
            rejected = float((~accept[~wanted_array]).mean())
            candidate = {"feature": name, "threshold": fitted["threshold"],
                         "max_conflict_gap": None if limit is None else round(float(limit), 5),
                         "balanced_accuracy": round((kept + rejected) / 2, 4),
                         "wanted_kept": int(accept[wanted_array].sum()), "unwanted_rejected": int((~accept[~wanted_array]).sum()),
                         "gap_in_std": fitted["gap_in_std"]}
            if best is None or (candidate["balanced_accuracy"], candidate["gap_in_std"]) > (best["balanced_accuracy"], best["gap_in_std"]):
                best = candidate
    return best


def choose_gated(rows: list[dict], wanted: list[bool], gate_key: str, features=FEATURES) -> dict:
    """Choose a signal threshold together with a lower limit on a second signal (the gate).

    For each candidate gate limit (none, or a midpoint between neighbouring
    calibration values of gate_key) the items below the limit are rejected and
    the best signal threshold is fitted on the rest with choose_threshold; the
    combination with the best balanced accuracy over all items wins (ties: no
    gate first, then the widest gap). With no gate the result equals the plain
    signal choice.
    """
    wanted_array = np.asarray(wanted, dtype=bool)
    gate_values = sorted({row[gate_key] for row in rows if row.get(gate_key) is not None})
    limits = [None] + [(a + b) / 2 for a, b in zip(gate_values[:-1], gate_values[1:])]
    best = None
    for limit in limits:
        gated = np.array([limit is not None and row.get(gate_key) is not None and row[gate_key] < limit for row in rows])
        free = ~gated
        if not free.any():
            continue
        for name in features:
            values = np.array([row[name] for row in rows], dtype=float)
            if wanted_array[free].all():
                fitted = {"threshold": round(float(values[free].min()) - 1e-6, 6), "gap_in_std": 0.0}
            elif not wanted_array[free].any():
                fitted = {"threshold": round(float(values[free].max()) + 1e-6, 6), "gap_in_std": 0.0}
            else:
                fitted = choose_threshold(values[free].tolist(), wanted_array[free].tolist())
            accept = free & (values >= fitted["threshold"])
            kept = float(accept[wanted_array].mean())
            rejected = float((~accept[~wanted_array]).mean())
            candidate = {"feature": name, "threshold": fitted["threshold"], "max_conflict_gap": None,
                         "gate": gate_key, "gate_limit": None if limit is None else round(float(limit), 4),
                         "balanced_accuracy": round((kept + rejected) / 2, 4),
                         "wanted_kept": int(accept[wanted_array].sum()), "unwanted_rejected": int((~accept[~wanted_array]).sum()),
                         "gap_in_std": fitted["gap_in_std"]}
            key = (candidate["balanced_accuracy"], limit is None, candidate["gap_in_std"])
            if best is None or key > best[0]:
                best = (key, candidate)
    return best[1]
