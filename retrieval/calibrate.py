"""Choose the rejection rule on a calibration set, keeping the newest queries for testing.

    python -m retrieval.calibrate --index index_tiles --calibration eval/calibration_queries.json \
        --extra-queries queries.json --extra-ids Q01-Q13 --extra-sets P,R,S,T,U,V

The calibration set is the author's own present/absent queries
(eval/calibration_queries.json) plus, optionally, official queries from
earlier stages with their labelled windows (--extra-ids). For every item the
normal search runs and the evidence signals of retrieval/rejection.py are
measured at its best frame. An answer is "wanted" when the evidence exists and
the best frame shows it: for the author's present items, the top frame is in the
named video; for official items, it lies inside a labelled window. Absent items
and wrong answers are "unwanted", because returning them is a false match.
For each signal the threshold with the best balanced accuracy is found, and the
signal that separates wanted from unwanted answers best (ties: widest gap)
becomes the rule, saved to retrieval/rejection_rule.json, which main.py search
loads by default. Labelled sets can be added with --extra-sets once they have
served as untouched tests. Queries not named in --extra-ids or --extra-sets are
never read here.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from retrieval.index_store import load_index
from retrieval.rejection import DEFAULT_RULE_PATH, FEATURES, WORD_SETS, RejectionRule, choose_gated, choose_rule, choose_threshold, evidence_features
from retrieval.search import POOLING_MODES, PROMPT_MODES, Searcher, check_same_frames, default_evidence, fuse_scores, load_queries

logger = logging.getLogger(__name__)


def load_calibration(path: str | Path) -> list[dict]:
    """Read the author's calibration queries: id, text, present and (for present ones) video_id."""
    items = json.loads(Path(path).read_text(encoding="utf-8"))["queries"]
    for item in items:
        if not {"id", "text", "present"} <= set(item):
            raise ValueError(f"Calibration item needs id, text and present: {item}")
    return items


def expand_ids(spec: str | None) -> list[str]:
    """'Q01-Q13' or 'Q01,Q02' into a list of IDs."""
    if not spec:
        return []
    ids = []
    for part in spec.split(","):
        if "-" in part:
            start, end = part.split("-")
            prefix = start.rstrip("0123456789")
            width = len(start) - len(prefix)
            ids += [f"{prefix}{number:0{width}d}" for number in range(int(start[len(prefix):]), int(end[len(prefix):]) + 1)]
        else:
            ids.append(part.strip())
    return ids


def official_items(queries_path, truth_path, ids: list[str]) -> list[dict]:
    """Official queries named in ids, with their labelled windows (empty means absent)."""
    if not ids:
        return []
    queries = {q["id"]: q for q in load_queries(queries_path)}
    truth = {str(item["id"]): item["windows"] for item in json.loads(Path(truth_path).read_text(encoding="utf-8"))["queries"]}
    missing = [query_id for query_id in ids if query_id not in queries or query_id not in truth]
    if missing:
        raise ValueError(f"No query text or label for {missing}")
    return [{"id": query_id, "text": queries[query_id]["text"], "present": bool(truth[query_id]), "windows": truth[query_id]}
            for query_id in ids]


def set_items(sets_path, names: list[str]) -> list[dict]:
    """Every query of the named labelled sets in eval/test_sets.json, with its windows."""
    if not names:
        return []
    entries = {entry["name"]: entry for entry in json.loads(Path(sets_path).read_text(encoding="utf-8"))["sets"]}
    unknown = [name for name in names if name not in entries]
    if unknown:
        raise ValueError(f"Unknown sets {unknown}; known: {sorted(entries)}")
    items = []
    for name in names:
        entry = entries[name]
        ids = [query["id"] for query in load_queries(entry["queries"])]
        items += official_items(entry["queries"], entry["truth"], ids)
    return items


def answer_wanted(item: dict, top: dict) -> bool:
    """True when the evidence exists and the top frame shows it."""
    if not item["present"]:
        return False
    if "windows" in item:
        return any(top["video_id"] == w["video_id"] and w["start_s"] <= top["time_s"] <= w["end_s"] for w in item["windows"])
    return top["video_id"] == item.get("video_id")


def calibrate(index_dir, items: list[dict], prompt_mode: str = "caption", pooling: str = "focus",
              routing: bool = False, evidence_index=None, evidence_pooling: str = "focus",
              word_sets: tuple[str, ...] = WORD_SETS, neighbours: int = 0,
              object_check: bool = False, fuse: float = 0.0) -> tuple[RejectionRule, dict]:
    """Measure every signal on the calibration items, for each word set, and pick the rule.

    The word set ("all" words or only the "target" words) with the higher
    balanced accuracy wins; on a tie "target" wins, because scenery words
    should not decide on their own.
    """
    from retrieval.encoder import ClipEncoder

    index = load_index(index_dir)
    encoder = ClipEncoder(index.manifest["encoder"]["model_name"], index.manifest["encoder"]["pretrained"])
    searcher = Searcher(index, encoder, prompt_mode, pooling, routing)
    checker = None
    if evidence_index:
        second = load_index(evidence_index)
        check_same_frames(index, second)
        second_encoder = ClipEncoder(second.manifest["encoder"]["model_name"], second.manifest["encoder"]["pretrained"])
        checker = Searcher(second, second_encoder, prompt_mode, evidence_pooling)
    texts = [item["text"] for item in items]
    scores = searcher.score(texts)
    if fuse > 0:
        if checker is None:
            raise ValueError("--fuse needs an evidence index")
        scores = fuse_scores(scores, checker.score(texts), fuse)
    places = [None] * len(items)
    if routing:
        scores, places = searcher.route(texts, scores)

    by_words = {}
    for word_set in word_sets:
        rows = []
        for item, row_scores, place in zip(items, scores, places):
            features = evidence_features(searcher, item["text"], row_scores, checker, word_set, neighbours)
            top = index.frames[int(np.argmax(row_scores))]
            rows.append({
                "id": item["id"], "present": item["present"], "wanted": answer_wanted(item, top), "text": item["text"],
                "top_video": top["video_id"], "top_time_s": top["time_s"],
                **{name: round(features[name], 5) for name in FEATURES},
                "object_z": features["object_z"],
                "conflict_gap": place["conflict_gap"] if place else None,
                "place_video": place["place_video"] if place else None,
                "place_margin": place["place_margin"] if place else None,
                "weakest_word": features["weakest_word"], "word_support": features["word_support"],
            })
        wanted = [row["wanted"] for row in rows]
        per_feature = {name: choose_threshold([row[name] for row in rows], wanted) for name in FEATURES}
        combined = choose_rule(rows, wanted) if routing else None
        if combined:
            best = combined
        elif object_check:
            best = choose_gated(rows, wanted, "object_z")
        else:
            name = max(FEATURES, key=lambda f: (per_feature[f]["balanced_accuracy"], per_feature[f]["gap_in_std"]))
            best = {"feature": name, "max_conflict_gap": None, **per_feature[name]}
        by_words[word_set] = {"rows": rows, "wanted": wanted, "per_feature": per_feature, "combined": combined, "best": best}

    chosen_words = max(word_sets, key=lambda w: (by_words[w]["best"]["balanced_accuracy"], w == "target"))
    chosen = by_words[chosen_words]
    best = chosen["best"]
    rule = RejectionRule(best["feature"], best["threshold"], prompt_mode, pooling, routing, best["max_conflict_gap"], chosen_words,
                         neighbours, best.get("gate_limit"), fuse)
    report = {
        "index": str(index_dir),
        "prompt_mode": prompt_mode,
        "pooling": pooling,
        "routing": routing,
        "evidence_index": str(evidence_index) if evidence_index else None,
        "evidence_pooling": evidence_pooling if evidence_index else None,
        "calibration_ids": [row["id"] for row in chosen["rows"]],
        "wanted_answers": sum(chosen["wanted"]),
        "unwanted_answers": len(chosen["wanted"]) - sum(chosen["wanted"]),
        "word_sets": {w: {"best": v["best"], "per_feature": v["per_feature"], "combined_rule": v["combined"]}
                      for w, v in by_words.items()},
        "chosen_words": chosen_words,
        "neighbours": neighbours,
        "object_check": object_check,
        "fuse": fuse,
        "chosen_feature": best["feature"],
        "combined_rule": chosen["combined"],
        "per_feature": chosen["per_feature"],
        "items": chosen["rows"],
        "items_by_word_set": {w: v["rows"] for w, v in by_words.items()},
    }
    return rule, report


def main() -> int:
    """Command line: calibrate and save the rejection rule."""
    parser = argparse.ArgumentParser(description="Calibrate the NOT_FOUND rejection rule.")
    parser.add_argument("--index", required=True)
    parser.add_argument("--calibration", default="eval/calibration_queries.json", help="The author's own present/absent queries")
    parser.add_argument("--extra-queries", default="queries.json", help="Official queries file, used only for --extra-ids")
    parser.add_argument("--extra-ids", default=None, help="Official query IDs to add to calibration, e.g. Q01-Q13")
    parser.add_argument("--truth", default="eval/ground_truth.json")
    parser.add_argument("--extra-sets", default=None,
                        help="Names of labelled sets in --sets-file to add to calibration, e.g. P,R,S,T,U,V")
    parser.add_argument("--sets-file", default="eval/test_sets.json")
    parser.add_argument("--prompt-mode", choices=PROMPT_MODES, default="caption")
    parser.add_argument("--pooling", choices=POOLING_MODES, default="full")
    parser.add_argument("--route", action="store_true", help="Experimental: calibrate with place routing and a conflict limit")
    parser.add_argument("--evidence-index", default=None,
                        help="Index over the same frames whose model checks the words; default INDEX/evidence when it exists")
    parser.add_argument("--no-evidence", action="store_true", help="Check the words with the search model itself")
    parser.add_argument("--evidence-pooling", choices=POOLING_MODES, default="focus")
    parser.add_argument("--fuse", type=float, default=0.0,
                        help="Weight of the evidence model in the ranking (0 = search model only, 0.5 = equal)")
    parser.add_argument("--object-check", action="store_true",
                        help="Also fit a lower limit on how much the object alone stands out at the chosen frame")
    parser.add_argument("--neighbours", type=int, default=1,
                        help="Sampled frames on each side of the chosen frame averaged in the word test (0 = chosen frame only)")
    parser.add_argument("--words", choices=WORD_SETS + ("both",), default="both",
                        help="Which query words the evidence test uses; both compares them and keeps the better")
    parser.add_argument("--out", default=str(DEFAULT_RULE_PATH), help="Where to save the chosen rule")
    parser.add_argument("--report", default=None, help="Optional JSON with every item's signals")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        extra_sets = [name.strip() for name in args.extra_sets.split(",")] if args.extra_sets else []
        items = (load_calibration(args.calibration) + official_items(args.extra_queries, args.truth, expand_ids(args.extra_ids))
                 + set_items(args.sets_file, extra_sets))
        duplicates = sorted({item["id"] for item in items if [i["id"] for i in items].count(item["id"]) > 1})
        if duplicates:
            raise ValueError(f"Calibration IDs appear twice: {duplicates}")
        evidence_index = args.evidence_index or (None if args.no_evidence else default_evidence(args.index))
        word_sets = WORD_SETS if args.words == "both" else (args.words,)
        rule, report = calibrate(args.index, items, args.prompt_mode, args.pooling, args.route,
                                 evidence_index, args.evidence_pooling, word_sets, args.neighbours, args.object_check, args.fuse)
    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        return 1

    rule.save(args.out, {"evidence_index": report["evidence_index"], "evidence_pooling": report["evidence_pooling"],
                         "chosen_on": f"{len(items)} calibration items: {args.calibration}"
                                      + (f" plus {args.extra_ids}" if args.extra_ids else "")
                                      + (f" plus sets {args.extra_sets}" if args.extra_sets else ""),
                         "calibration": report["word_sets"][rule.words]["best"]})
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nid   present wanted top      place   gap     top_score peak_z  min_support mean_support object_z weakest word")
    for row in report["items"]:
        gap = "-" if row["conflict_gap"] is None else f"{row['conflict_gap']:.4f}"
        print(f"{row['id']:4} {str(row['present']):7} {str(row['wanted']):6} {row['top_video']}@{row['top_time_s']:<5} "
              f"{str(row['place_video']):7} {gap:7} {row['top_score']:<9.4f} {row['peak_z']:<7.3f} {row['min_support']:<11.4f} "
              f"{row['mean_support']:<12.4f} {row['object_z']:<8.2f} {row['weakest_word']}")
    for word_set, summary in report["word_sets"].items():
        print(f"\nwords={word_set:6} feature       threshold  balanced acc  wanted kept   unwanted rejected  gap (std)")
        for name, result in summary["per_feature"].items():
            print(f"{'':13}{name:13} {result['threshold']:<10} {result['balanced_accuracy']:<13} "
                  f"{result['wanted_kept']}/{report['wanted_answers']:<11} {result['unwanted_rejected']}/{report['unwanted_answers']:<16} "
                  f"{result['gap_in_std']}")
    if report["combined_rule"]:
        c = report["combined_rule"]
        print(f"\nwith place conflict: balanced acc {c['balanced_accuracy']}, wanted kept {c['wanted_kept']}/{report['wanted_answers']}, "
              f"unwanted rejected {c['unwanted_rejected']}/{report['unwanted_answers']}")
    conflict = "" if rule.max_conflict_gap is None else f" or conflict_gap > {rule.max_conflict_gap}"
    gate = "" if rule.min_object_z is None else f" or object_z < {rule.min_object_z}"
    best = report["word_sets"][rule.words]["best"]
    print(f"best with this rule: balanced acc {best['balanced_accuracy']}, wanted kept {best['wanted_kept']}/{report['wanted_answers']}, "
          f"unwanted rejected {best['unwanted_rejected']}/{report['unwanted_answers']}")
    print(f"chosen rule: prompts={rule.prompt_mode}, fuse={rule.fuse}, words={rule.words}, neighbours={rule.neighbours}, "
          f"NOT_FOUND when {rule.feature} < {rule.threshold}{conflict}{gate}  (saved to {args.out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
