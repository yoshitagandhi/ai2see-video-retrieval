"""Event order: answer queries such as "X after Y" or "Before Y, show X".

A query that names two moments is split into the main event (what to show)
and the condition event (the moment the main event must come after or before).
Both are scored on every frame with the search model. In each video the
condition's run is found: the frames around its best (smoothed) frame whose
score stays at least halfway between the video's median and that best score,
allowing short dips of up to MAX_GAP_S. How the run becomes one moment depends
on the condition's verb:

  arrival  ("arrives", "appears", "enters", "drives in", "puts ... on",
            "picks ... up", "stands up", ...) the state begins at the run's start
  leaving  ("is gone", "has left", "rides off", "walks away", "disappears", ...)
           the subject is last seen at the run's end; "X and Y are gone" gives
           each subject its own run and the latest end counts
  action   (anything else, such as "bending down over a bag"): "after" means
           after the run ends and "before" means before it starts

Only frames on the asked-for side of that moment may answer. Each video is
rated by its best allowed main-event score (a z-score over all frames) plus a
condition score, and its best allowed main frame is the answer. The condition
score is, by default, how far the condition rises within that video: its
smoothed peak minus the video's median, in standard deviations of the
condition's scores over all frames ("contrast"). An event is a change, so a
video whose every frame looks a little like the condition (a seller in a blue
shirt behind a table of drinks, for "someone in light blue at the drinks
table") does not gain from it. The first version used the condition's highest
z-score instead ("peak"), which rewards that kind of scene likeness; it is kept
as an option. When no video has an allowed frame, the query is searched as
usual. RUN_LEVEL and MAX_GAP_S were set before any order query was run and have
not been tuned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from retrieval.search import LEADING_INSTRUCTION, standardise

RUN_LEVEL = 0.5
MAX_GAP_S = 1.0
CONDITION_SCORES = ("contrast", "peak")
RELATIONS = {"after": "after", "once": "after", "before": "before", "until": "before"}
LEADING_ORDER = re.compile(r"^(after|before|once|until)\s+(.+?),\s*(.+)$", re.IGNORECASE)
TRAILING_ORDER = re.compile(r"^(.+?),?\s+(after|before|once|until)\s+(.+)$", re.IGNORECASE)
LEAVING = re.compile(
    r"\bgone\b|\b(?:has|have|had)\s+left\b|\bleaves?\b|\bleaving\b|\bdisappear\w*|\bexit(?:s|ed|ing)?\b"
    r"|\bout\s+of\s+(?:view|sight|frame)\b|\baway\b|\boff\b|\bpassed\b",
    re.IGNORECASE,
)
ARRIVAL = re.compile(
    r"\barriv\w*|\bappear(?:s|ed|ing)?\b|\benter(?:s|ed|ing)?\b|\breach(?:es|ed|ing)?\b|\bshows?\s+up\b"
    r"|\b(?:comes?|came|coming|walks?|walked|walking|drives?|drove|driving|rides?|rode|riding|steps?|stepped)\s+in\b"
    r"|\b(?:puts?|putting)\b.*\bon\b|\b(?:picks?|picked|picking)\b.*\bup\b"
    r"|\b(?:sits?|sat|sitting)\s+down\b|\b(?:stands?|stood|standing|gets?|got|getting)\s+up\b"
    r"|\b(?:starts?|started|begins?|began)\b",
    re.IGNORECASE,
)
LEAVING_WORDS = re.compile(
    r"\b(?:has|have|had|is|are|was|were|been|gone|left|leaves?|leaving|disappear\w*|exit(?:s|ed|ing)?"
    r"|out\s+of\s+(?:view|sight|frame)|away|off|passed|ridden|driven|walked|rode|drove|went|moved)\b",
    re.IGNORECASE,
)
NOT_A_SUBJECT = {"something", "nothing", "anything", "everything", "evening", "morning"}


@dataclass
class OrderQuery:
    """A query split into the event to show and the event it must follow or precede."""

    main: str
    condition: str
    relation: str
    kind: str
    parts: list[str] = field(default_factory=list)


def resolve_there(condition: str, main: str) -> str:
    """Replace "there" in the condition with the last place the main clause names ("the drinks table")."""
    if not re.search(r"\bthere\b", condition, re.IGNORECASE):
        return condition
    starts = [match.start() for match in re.finditer(r"\bthe\b", main, re.IGNORECASE)]
    if not starts:
        return condition
    place = main[starts[-1]:].strip()
    return re.sub(r"\bthere\b", f"at {place}", condition, flags=re.IGNORECASE)


def with_subject(condition: str) -> str:
    """Give a condition that starts with a verb ("bending down over a bag") a subject: "a person bending ..."."""
    first = condition.split()[0].lower() if condition.split() else ""
    if first.endswith("ing") and first not in NOT_A_SUBJECT:
        return f"a person {condition}"
    return condition


def parse_order(text: str) -> OrderQuery | None:
    """Split "X after Y", "X, before Y" or "After Y, X" (also once/until); None when the query names one moment."""
    description = LEADING_INSTRUCTION.sub("", text).strip().rstrip(".")
    leading = LEADING_ORDER.match(description)
    if leading:
        word, condition, main = leading.group(1), leading.group(2), leading.group(3)
    else:
        trailing = TRAILING_ORDER.match(description)
        if not trailing:
            return None
        main, word, condition = trailing.group(1), trailing.group(2), trailing.group(3)
    main = LEADING_INSTRUCTION.sub("", main).strip(" ,")
    condition = condition.strip(" ,")
    if not main or not condition:
        return None
    relation = RELATIONS[word.lower()]
    if LEAVING.search(condition):
        subject = re.sub(r"\s+", " ", LEAVING_WORDS.sub(" ", condition)).strip(" ,")
        parts = [part.strip() for part in re.split(r"\s+and\s+", subject) if part.strip()] or [condition]
        return OrderQuery(main, condition, relation, "leaving", parts)
    condition = with_subject(resolve_there(condition, main))
    kind = "arrival" if ARRIVAL.search(condition) else "action"
    return OrderQuery(main, condition, relation, kind, [condition])


def smooth(values: np.ndarray) -> np.ndarray:
    """Mean of each value and its two neighbours (one at the ends)."""
    if len(values) < 3:
        return values.astype(float)
    padded = np.concatenate([[values[0]], values, [values[-1]]]).astype(float)
    return (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0


def find_run(times: np.ndarray, scores: np.ndarray, level: float = RUN_LEVEL, max_gap_s: float = MAX_GAP_S) -> dict:
    """The stretch of time around a video's best frame where an event is seen.

    times must be sorted. The smoothed score must stay at least `level` of the
    way from the video's median to its peak; up to max_gap_s of lower frames
    inside the run are allowed.
    """
    curve = smooth(scores)
    peak = int(np.argmax(curve))
    median = float(np.median(curve))
    threshold = median + level * (float(curve[peak]) - median)
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    allowed_misses = int(round(max_gap_s / step)) if step > 0 else 0
    bounds = []
    for direction in (-1, 1):
        edge, misses, position = peak, 0, peak
        while 0 <= position + direction < len(curve):
            position += direction
            if curve[position] >= threshold:
                edge, misses = position, 0
            else:
                misses += 1
                if misses > allowed_misses:
                    break
        bounds.append(edge)
    return {"start_s": float(times[bounds[0]]), "end_s": float(times[bounds[1]]), "peak_s": float(times[peak])}


def event_time(order: OrderQuery, runs: list[dict]) -> float:
    """The one moment the main event must come after or before."""
    if order.kind == "leaving":
        return max(run["end_s"] for run in runs)
    if order.kind == "arrival":
        return runs[0]["start_s"]
    return runs[0]["end_s"] if order.relation == "after" else runs[0]["start_s"]


def condition_contrast(scores: np.ndarray, spread: float) -> float:
    """How far a condition rises within one video: smoothed peak minus median, in units of `spread`."""
    curve = smooth(scores)
    return float((curve.max() - np.median(curve)) / spread) if spread > 0 else 0.0


def apply_order(searcher, order: OrderQuery, condition_score: str = "contrast") -> tuple[np.ndarray | None, dict]:
    """Main-event scores restricted to the allowed frames of the best video (-inf elsewhere), and a report.

    Returns None for the scores when no video has a frame on the asked-for side.
    """
    if condition_score not in CONDITION_SCORES:
        raise ValueError(f"Unknown condition score '{condition_score}', expected one of {CONDITION_SCORES}")
    raw = searcher.score([order.main] + order.parts)
    main_scores, condition_scores = raw[0], raw[1:]
    main_z, condition_z = standardise(raw[:1])[0], standardise(condition_scores)
    frames = searcher.index.frames
    videos = np.array([frame["video_id"] for frame in frames])
    times = np.array([float(frame["time_s"]) for frame in frames])
    spreads = condition_scores.std(axis=1)
    report = {"main": order.main, "condition": order.condition, "parts": order.parts, "relation": order.relation,
              "kind": order.kind, "condition_score": condition_score, "videos": {}, "chosen_video": None, "applied": False}
    best = None
    for video in sorted(set(videos.tolist())):
        rows = np.where(videos == video)[0]
        rows = rows[np.argsort(times[rows], kind="stable")]
        runs = [find_run(times[rows], part_scores[rows]) for part_scores in condition_scores]
        moment = event_time(order, runs)
        allowed = rows[times[rows] > moment] if order.relation == "after" else rows[times[rows] < moment]
        condition_peak = float(np.mean([part_z[rows].max() for part_z in condition_z]))
        contrast = float(np.mean([condition_contrast(part[rows], spread) for part, spread in zip(condition_scores, spreads)]))
        entry = {"runs": runs, "event_time_s": moment, "allowed_frames": int(len(allowed)),
                 "condition_peak_z": round(condition_peak, 4), "condition_contrast": round(contrast, 4)}
        if len(allowed):
            main_best = float(main_z[allowed].max())
            entry["main_best_z"] = round(main_best, 4)
            entry["total"] = round(main_best + (contrast if condition_score == "contrast" else condition_peak), 4)
            if best is None or entry["total"] > best[0]:
                best = (entry["total"], video, allowed)
        report["videos"][video] = entry
    if best is None:
        return None, report
    restricted = np.full(main_scores.shape, -np.inf)
    restricted[best[2]] = main_scores[best[2]]
    report["chosen_video"] = best[1]
    report["applied"] = True
    return restricted, report
