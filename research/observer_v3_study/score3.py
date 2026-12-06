#!/usr/bin/env python3
"""Score the third study (PROTOCOL.md sections 5-6).

    python research/observer_v3_study/score3.py [--data DIR]

A packet's verdict is the majority of the three judges' valid answers. Every
planned edge of every world appears once per arm. Writes DATA/results.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "deployed_transition_study"))

import score  # noqa: E402
from scape_gateway.landmarks import ARRIVED, POSITIONS  # noqa: E402

JUDGES = ("google/gemini-3.1-pro-preview", "openai/gpt-5.6-sol", "anthropic/claude-sonnet-5.5")
ARMS = ("ARR", "CLK", "DEC")
COMPARISONS = (("ARR", "CLK"), ("DEC", "CLK"), ("DEC", "ARR"), ("D35", "CLK"), ("D35", "DEC"),
               ("GFL", "CLK"), ("GFL", "DEC"), ("GFL", "D35"), ("DEC", "OBS"), ("OBS", "CLK"),
               ("D35", "OBS"), ("GFL", "OBS"))
CLASSES = ("grounded", "premature", "undecided", "missed", "unmet", "unreached")
SECONDS = 240.0
SEED, RESAMPLES = 20261007, 10_000


def vote(answer: dict | None, kind: str) -> bool | None:
    """One judge's yes/no on a packet, or None when it gave no usable answer."""

    if answer is None or answer.get("status") != "ok":
        return None
    if kind == "P":
        return answer["shows"] == "yes" if answer.get("shows") in ("yes", "no", "unsure") else None
    return answer["position"] in ARRIVED if answer.get("position") in POSITIONS else None


def majority(votes: list[bool | None]) -> str:
    valid = [v for v in votes if v is not None]
    yes, no = sum(valid), len(valid) - sum(valid)
    return "yes" if yes > no else "no" if no > yes else "tie"


def classify(edge: dict, run: dict | None, verdicts: dict[tuple, str]) -> dict:
    out = {"source": edge["source"], "target": edge["target"], "landmark": edge.get("landmark")}
    if run is None or not run["rows"]:
        return {**out, "class": "unreached", "why": "no valid session"}
    stay = next((v for v in score.visits(run["rows"]) if v["node"] == edge["source"]), None)
    if stay is None:
        return {**out, "class": "unreached"}
    last_chunk = run["rows"][-1]["chunk_id"]
    commit = next((c for c in run["summary"]["commits"]
                   if c["source_node_id"] == edge["source"] and c["target_node_id"] == edge["target"]
                   and c["applied_before_chunk"] is not None and c["applied_before_chunk"] <= last_chunk), None)
    where = (run["name"], edge["source"])
    if commit is None:
        end = verdicts.get(("E", *where))
        return {**out, "class": "missed" if end == "yes" else "unmet", "end_of_scene": end}
    chunk = commit["applied_before_chunk"]
    verdict = verdicts.get(("C", *where))
    return {**out, "class": {"yes": "grounded", "no": "premature"}.get(verdict, "undecided"),
            "commit_chunk": chunk, "source_of_decision": commit["request_id"].split("-")[0],
            "scene_seconds_at_commit": round(score.time_of(run, chunk) - run["time"][stay["first"]], 2),
            "persist_4": verdicts.get(("P4", *where)), "persist_8": verdicts.get(("P8", *where))}


def sign_flip_p(diffs: list[Fraction]) -> float:
    """Exact two-sided sign-flip p for the mean of paired differences."""

    scale = 1
    for d in diffs:
        scale = scale * d.denominator // __import__("math").gcd(scale, d.denominator)
    steps = [abs(int(d * scale)) for d in diffs]
    observed = abs(sum(int(d * scale) for d in diffs))
    sums = Counter({0: 1})
    for step in steps:
        nxt: Counter = Counter()
        for total, count in sums.items():
            nxt[total + step] += count
            nxt[total - step] += count
        sums = nxt
    return sum(count for total, count in sums.items() if abs(total) >= observed) / 2 ** len(steps)


def paired(first: list[Fraction], second: list[Fraction]) -> dict:
    diffs = [a - b for a, b in zip(first, second)]
    n = len(diffs)
    rng = random.Random(SEED)
    floats = [float(d) for d in diffs]
    means = sorted(sum(rng.choice(floats) for _ in range(n)) / n for _ in range(RESAMPLES))
    return {"n_worlds": n, "first_mean": round(float(sum(first)) / n, 4), "second_mean": round(float(sum(second)) / n, 4),
            "mean_difference": round(sum(floats) / n, 4),
            "bootstrap_95": [round(means[int(0.025 * RESAMPLES)], 4), round(means[int(0.975 * RESAMPLES) - 1], 4)],
            "sign_flip_p": sign_flip_p(diffs),
            "first_higher": sum(d > 0 for d in diffs), "second_higher": sum(d < 0 for d in diffs),
            "tied": sum(d == 0 for d in diffs)}


MEASURES = {
    "net": lambda es: Fraction(sum(e["class"] == "grounded" for e in es) - sum(e["class"] == "premature" for e in es), len(es)),
    "grounded": lambda es: Fraction(sum(e["class"] == "grounded" for e in es), len(es)),
    "premature": lambda es: Fraction(sum(e["class"] == "premature" for e in es), len(es)),
    "committed": lambda es: Fraction(sum("commit_chunk" in e for e in es), len(es)),
}


def analyse(worlds: dict, runs: dict, verdicts: dict) -> dict:
    edges = {(pid, arm): [classify(edge, runs[pid, arm], verdicts) for edge in worlds[pid]["planned_edges"]]
             for pid in worlds for arm in ARMS}
    block: dict = {"by_arm": {}, "paired": {}, "per_world": {pid: {arm: edges[pid, arm] for arm in ARMS}
                                                              for pid in sorted(worlds)}}
    for arm in ARMS:
        flat = [edge for pid in worlds for edge in edges[pid, arm]]
        counts = Counter(edge["class"] for edge in flat)
        confirmed = [edge for edge in flat if "commit_chunk" in edge]
        block["by_arm"][arm] = {
            "planned": len(flat), **{label: counts.get(label, 0) for label in CLASSES}, "confirmed": len(confirmed),
            "scene_seconds_at_commit": score.spread([edge["scene_seconds_at_commit"] for edge in confirmed]),
            "persist_4": dict(Counter(str(edge["persist_4"]) for edge in confirmed)),
            "persist_8": dict(Counter(str(edge["persist_8"]) for edge in confirmed)),
        }
    for name, measure in MEASURES.items():
        per_arm = {arm: [measure(edges[pid, arm]) for pid in sorted(worlds)] for arm in ARMS}
        block["paired"][name] = {f"{a}-{b}": paired(per_arm[a], per_arm[b]) for a, b in COMPARISONS}
    return block


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "output" / "observer_v3_study")
    parser.add_argument("--arms", default="ARR,CLK,DEC", help="arms that were run, e.g. CLK,DEC")
    args = parser.parse_args()
    data = args.data
    arms = tuple(args.arms.split(","))
    globals().update(ARMS=arms, COMPARISONS=tuple(pair for pair in COMPARISONS if set(pair) <= set(arms)))
    score.ANALYSIS_SECONDS = SECONDS
    worlds = json.loads((data / "worlds.json").read_text(encoding="utf-8"))
    packets = score.read_jsonl(data / "packets" / "packets.jsonl")
    answers = [score.first_answers(data / "packets" / f"answers-{model.replace('/', '_')}.jsonl") for model in JUDGES]
    runs = {(pid, arm): score.load_run(data, pid, arm) for pid in worlds for arm in ARMS}

    def tag(packet: dict) -> tuple:
        kind = packet["type"] if packet["type"] != "P" else f"P{packet['key']['offset']}"
        return (kind, packet["key"]["run"], packet["key"]["source"])

    votes = {p["id"]: [vote(a.get(p["id"]), p["type"]) for a in answers] for p in packets}
    results: dict = {"judges": list(JUDGES), "analysis_seconds": SECONDS,
                     "planned_edges": sum(len(w["planned_edges"]) for w in worlds.values()),
                     "packets": dict(Counter(p["type"] for p in packets))}
    results["majority"] = analyse(worlds, runs, {tag(p): majority(votes[p["id"]]) for p in packets})
    for index, model in enumerate(JUDGES):  # each judge alone, as a sensitivity check
        single = {tag(p): majority([votes[p["id"]][index]]) for p in packets}
        block = analyse(worlds, runs, single)
        results[f"judge_{index + 1}"] = {"model": model, "by_arm": block["by_arm"], "paired": block["paired"]}

    # Without the first judge (Gemini 3.1 Pro): for arms whose observer is a Gemini model.
    others = {tag(p): majority(votes[p["id"]][1:]) for p in packets}
    block = analyse(worlds, runs, others)
    results["without_judge_1"] = {"model": "majority of judges 2 and 3; a split is undecided",
                                  "by_arm": block["by_arm"], "paired": block["paired"]}

    position = [p for p in packets if p["type"] in "CE"]
    results["agreement"] = {"position_packets": len(position), "pairs": {}}
    for i, j in itertools.combinations(range(len(JUDGES)), 2):
        pairs = [(votes[p["id"]][i], votes[p["id"]][j]) for p in position
                 if votes[p["id"]][i] is not None and votes[p["id"]][j] is not None]
        results["agreement"]["pairs"][f"{i + 1}-{j + 1}"] = score.kappa(pairs)
    results["agreement"]["votes_for_arrived"] = dict(Counter(
        f"{sum(v for v in votes[p['id']] if v)}/{sum(v is not None for v in votes[p['id']])}" for p in position))
    results["sessions"] = {arm: {
        "with_frames": sum(bool(runs[pid, arm] and runs[pid, arm]["rows"]) for pid in worlds),
        "analysed_seconds": score.spread([runs[pid, arm]["rows"][-1]["t"] for pid in worlds
                                          if runs[pid, arm] and runs[pid, arm]["rows"]]),
        "attempts_over_one": sum(bool(runs[pid, arm] and runs[pid, arm]["summary"].get("attempt", 1) > 1) for pid in worlds),
    } for arm in ARMS}
    (data / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    for name in ("majority", "judge_1", "judge_2", "judge_3", "without_judge_1"):
        block = results[name]
        print(f"\n== {name} {block.get('model', '')}")
        for arm in ARMS:
            row = block["by_arm"][arm]
            print(" ", arm, {label: row[label] for label in ("planned", "confirmed", *CLASSES)},
                  "| scene s", row["scene_seconds_at_commit"].get("median"), "| +4", row["persist_4"], "+8", row["persist_8"])
        for measure, pairs in block["paired"].items():
            for pair, stats in pairs.items():
                print(f"  {measure:9s} {pair} {stats['mean_difference']:+.3f} {stats['bootstrap_95']} "
                      f"p={stats['sign_flip_p']:.3g} ({stats['first_higher']}/{stats['second_higher']}/{stats['tied']})")
    print("\nagreement", json.dumps(results["agreement"]))
    print("sessions", json.dumps(results["sessions"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
