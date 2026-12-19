"""Score answers.json files against the labels, including NOT_FOUND decisions.

    python -m retrieval.check_answers --answers baseline=experiments/stage3_baseline/answers.json updated=answers.json

Each answer is put in one of five groups:
  correct          FOUND inside a labelled window of a present query
  wrong_location   FOUND outside every window of a present query (a false match)
  missed           NOT_FOUND on a present query
  false_match      FOUND on a query labelled absent
  correct_reject   NOT_FOUND on a query labelled absent
When two or more files are given, the change from the first to the last is listed:
false matches rejected, genuine matches lost and wrong answers withheld.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
GROUPS = ("correct", "wrong_location", "missed", "false_match", "correct_reject")


def load_labels(path: str | Path) -> dict[str, list[dict]]:
    """{query_id: windows}; an empty list means the query is labelled absent."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(item["id"]): item["windows"] for item in data["queries"]}


def classify(answer: dict, windows: list[dict]) -> str:
    """Name the group one answer falls into."""
    found = answer["status"] == "FOUND"
    if not windows:
        return "false_match" if found else "correct_reject"
    if not found:
        return "missed"
    inside = any(answer["video_id"] == w["video_id"] and w["start_s"] <= answer["time_s"] <= w["end_s"] for w in windows)
    return "correct" if inside else "wrong_location"


def score_file(answers: list[dict], labels: dict[str, list[dict]], ids: list[str] | None = None) -> dict:
    """Group every labelled answer, optionally only for some query IDs."""
    per_query = {a["id"]: classify(a, labels[a["id"]]) for a in answers if a["id"] in labels and (ids is None or a["id"] in ids)}
    counts = {group: sum(value == group for value in per_query.values()) for group in GROUPS}
    counts["right_decisions"] = counts["correct"] + counts["correct_reject"]
    counts["queries"] = len(per_query)
    return {"counts": counts, "per_query": per_query}


def compare(before: dict, after: dict) -> dict:
    """What changed between two scored files."""
    changes = {"false_matches_rejected": [], "genuine_matches_lost": [], "wrong_answers_withheld": [],
               "false_matches_kept": [], "other_changes": []}
    for query_id, old in before["per_query"].items():
        new = after["per_query"].get(query_id)
        if new is None or new == old:
            if old == "false_match" and new == old:
                changes["false_matches_kept"].append(query_id)
            continue
        if old == "false_match" and new == "correct_reject":
            changes["false_matches_rejected"].append(query_id)
        elif old == "correct" and new == "missed":
            changes["genuine_matches_lost"].append(query_id)
        elif old == "wrong_location" and new == "missed":
            changes["wrong_answers_withheld"].append(query_id)
        else:
            changes["other_changes"].append(f"{query_id}: {old} -> {new}")
    return changes


def main() -> int:
    """Command line: score one or more answers files and compare the first two."""
    parser = argparse.ArgumentParser(description="Score answers files against the labels.")
    parser.add_argument("--answers", nargs="+", required=True, help="NAME=PATH pairs")
    parser.add_argument("--truth", default="eval/ground_truth.json")
    parser.add_argument("--split", default="Q01-Q13=Q01,Q02,Q03,Q04,Q05,Q06,Q07,Q08,Q09,Q10,Q11,Q12,Q13;"
                                           "Q14-Q20=Q14,Q15,Q16,Q17,Q18,Q19,Q20;Q21-Q24=Q21,Q22,Q23,Q24",
                        help="Named subsets reported separately, NAME=ID,ID;NAME=ID")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        labels = load_labels(args.truth)
        named = [item.split("=", 1) for item in args.answers]
        files = {name: json.loads(Path(path).read_text(encoding="utf-8")) for name, path in named}
    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        return 1
    subsets = {"all": None}
    subsets.update({name: ids.split(",") for name, ids in (part.split("=", 1) for part in args.split.split(";") if part)})

    report = {name: {subset: score_file(answers, labels, ids) for subset, ids in subsets.items()} for name, answers in files.items()}
    print("\nfile       subset   queries correct wrong_loc missed false_match correct_reject right_decisions")
    for name, by_subset in report.items():
        for subset, scored in by_subset.items():
            c = scored["counts"]
            print(f"{name:10} {subset:8} {c['queries']:<7} {c['correct']:<7} {c['wrong_location']:<9} {c['missed']:<6} "
                  f"{c['false_match']:<11} {c['correct_reject']:<14} {c['right_decisions']}")
    names = list(files)
    if len(names) >= 2:
        changes = compare(report[names[0]]["all"], report[names[-1]]["all"])
        report["changes"] = {"from": names[0], "to": names[-1], **changes}
        print(f"\nchanges from {names[0]} to {names[-1]}:")
        for key, value in changes.items():
            print(f"  {key:24} {value}")
    print("\nper query:")
    for query_id in report[names[0]]["all"]["per_query"]:
        print("  " + query_id + "  " + "  ".join(f"{name}={report[name]['all']['per_query'].get(query_id)}" for name in names))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
