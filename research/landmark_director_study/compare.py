#!/usr/bin/env python3
"""Paired world-level comparison of the new LMD cohort with the historical arms.

    python research/landmark_director_study/compare.py [--chain DIR] [--fork DIR] [--out FILE]

Chain: the LMD cohort against run 1 of the replication study
(research/observer_v4_study/data: OBS, CLK, DEC). Classes for both are
recomputed in memory with score3's functions for the majority and each judge
alone (the saved results keep per-world classes for the majority only); the
recomputed historical majority must equal the saved one.
Fork: both cohorts are classified here with fork_score's functions and
keep_unknown=True (a missing or tied arrival verdict stays "undecided"), the
LMD cohort from DIR and OBS/HED/DEC from research/branch_study/data; the
historical result files are read, never rewritten.

Before any statistic, the join is checked: the same world IDs, the same
planned edges in the same order (chain), and the same fork edges, sides and
both tapes (fork). The unit is the world: a world's value is its share over its
65-edge plan slice (chain) or its two tapes (fork). Paired differences use
score3.paired (bootstrap interval, exact sign-flip test). Every judge set is
reported: the three-judge majority and each judge alone.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("research/observer_v3_study", "research/deployed_transition_study", "research/branch_study", ""):
    sys.path.insert(0, str(ROOT / sub))

import fork_score  # noqa: E402
import score3  # noqa: E402

CHAIN_HISTORY = ROOT / "research/observer_v4_study/data"
FORK_HISTORY = ROOT / "research/branch_study/data"
JUDGE_SETS = ("majority", "judge_1", "judge_2", "judge_3")
CHAIN_PAIRS = (("DEC", "LMD"), ("LMD", "OBS"), ("LMD", "CLK"))
FORK_PAIRS = (("DEC", "LMD"), ("LMD", "OBS"), ("LMD", "HED"))


def share(rows: list[dict], cls: str) -> Fraction:
    return Fraction(sum(r["class"] == cls for r in rows), len(rows))


def chain_classes(data: Path, arms: tuple[str, ...]) -> dict[str, dict]:
    """judge set -> per-world edge classes, recomputed with score3's own functions."""
    import score

    score3.ARMS = arms
    score3.COMPARISONS = ()
    score.ANALYSIS_SECONDS = score3.SECONDS
    worlds = json.loads((data / "worlds.json").read_text(encoding="utf-8"))
    packets = score.read_jsonl(data / "packets" / "packets.jsonl")
    answers = [score.first_answers(data / "packets" / f"answers-{m.replace('/', '_')}.jsonl") for m in score3.JUDGES]
    runs = {(pid, arm): score.load_run(data, pid, arm) for pid in worlds for arm in arms}

    def tag(packet: dict) -> tuple:
        kind = packet["type"] if packet["type"] != "P" else f"P{packet['key']['offset']}"
        return (kind, packet["key"]["run"], packet["key"]["source"])

    votes = {p["id"]: [score3.vote(a.get(p["id"]), p["type"]) for a in answers] for p in packets}
    out = {"majority": score3.analyse(worlds, runs, {tag(p): score3.majority(votes[p["id"]]) for p in packets})}
    for index in range(len(score3.JUDGES)):
        out[f"judge_{index + 1}"] = score3.analyse(
            worlds, runs, {tag(p): score3.majority([votes[p["id"]][index]]) for p in packets})
    return {name: block["per_world"] for name, block in out.items()}


def chain(new_dir: Path, history: Path = CHAIN_HISTORY) -> dict:
    new_all = chain_classes(new_dir, ("LMD",))
    old_all = chain_classes(history, ("OBS", "CLK", "DEC"))
    saved = json.loads((history / "results.json").read_text(encoding="utf-8"))["majority"]["per_world"]
    if any(old_all["majority"][p][a] != saved[p][a] for p in saved for a in ("OBS", "CLK", "DEC")):
        raise SystemExit("chain: recomputed historical majority classes differ from the saved results")
    out = {"history": str(history), "judges": {}}
    for name in JUDGE_SETS:
        new_pw, old_pw = new_all[name], old_all[name]
        if sorted(new_pw) != sorted(old_pw):
            raise SystemExit(f"chain {name}: world IDs differ")
        arms = {"LMD": {}, "OBS": {}, "CLK": {}, "DEC": {}}
        for pid in sorted(old_pw):
            plan = [(e["source"], e["target"]) for e in old_pw[pid]["DEC"]]
            for arm in ("OBS", "CLK", "DEC"):
                if [(e["source"], e["target"]) for e in old_pw[pid][arm]] != plan:
                    raise SystemExit(f"chain {name} {pid}: historical {arm} edge order differs")
            if [(e["source"], e["target"]) for e in new_pw[pid]["LMD"]] != plan:
                raise SystemExit(f"chain {name} {pid}: LMD edge order differs from the historical plan")
            arms["LMD"][pid] = new_pw[pid]["LMD"]
            for arm in ("OBS", "CLK", "DEC"):
                arms[arm][pid] = old_pw[pid][arm]
        worlds = sorted(old_pw)
        counts = {}
        for arm, per in arms.items():
            rows = [e for pid in worlds for e in per[pid]]
            times = [e["scene_seconds_at_commit"] for e in rows if "commit_chunk" in e]
            counts[arm] = {
                "edges": len(rows),
                **{c: sum(e["class"] == c for e in rows) for c in score3.CLASSES},
                "committed": len(times),
                "sessions_all_committed": sum(all("commit_chunk" in e for e in per[p]) for p in worlds),
                "sessions_all_grounded": sum(all(e["class"] == "grounded" for e in per[p]) for p in worlds),
                "cut_time_median_s": round(statistics.median(times), 1) if times else None,
                "cut_time_quartiles_s": ([round(q, 1) for q in statistics.quantiles(times, n=4, method="inclusive")]
                                         if len(times) > 1 else None),
            }
        paired = {}
        for measure in ("premature", "grounded"):
            values = {arm: [share(per[p], measure) for p in worlds] for arm, per in arms.items()}
            paired[measure] = {f"{a}-{b}": score3.paired(values[a], values[b]) for a, b in CHAIN_PAIRS}
        for measure, test in (("all_committed", lambda es: all("commit_chunk" in e for e in es)),
                              ("all_grounded", lambda es: all(e["class"] == "grounded" for e in es))):
            values = {arm: [Fraction(int(test(per[p]))) for p in worlds] for arm, per in arms.items()}
            paired[measure] = {f"{a}-{b}": score3.paired(values[a], values[b]) for a, b in CHAIN_PAIRS}
        out["judges"][name] = {"worlds": len(worlds), "counts": counts, "paired": paired}
    return out


def fork(new_dir: Path, history: Path = FORK_HISTORY) -> dict:
    new_worlds = json.loads((new_dir / "worlds.json").read_text(encoding="utf-8"))
    old_worlds = json.loads((history / "worlds.json").read_text(encoding="utf-8"))
    usable = sorted(p for p, w in old_worlds.items() if w.get("usable"))
    if sorted(p for p, w in new_worlds.items() if w.get("usable")) != usable:
        raise SystemExit("fork: usable world IDs differ")
    for pid in usable:
        strip = lambda w: [(e["edge_id"], e["side"], e["target"], e["landmark"]) for e in w["fork"]]  # noqa: E731
        if strip(new_worlds[pid]) != strip(old_worlds[pid]):
            raise SystemExit(f"fork {pid}: fork edges, sides or order differ")
    out = {"history": str(history), "judges": {}}
    judge_files = dict(zip(JUDGE_SETS, (fork_score.JUDGES,) + tuple((j,) for j in fork_score.JUDGES)))
    for name, judges in judge_files.items():
        new_pw = fork_score.classify(new_dir, fork_score.verdicts(new_dir, judges), ["LMD"], keep_unknown=True)
        old_pw = fork_score.classify(history, fork_score.verdicts(history, judges),
                                     ["OBS", "HED", "DEC"], keep_unknown=True)
        arms = {"LMD": {}, "OBS": {}, "HED": {}, "DEC": {}}
        for pid in usable:
            for arm, source in (("LMD", new_pw), ("OBS", old_pw), ("HED", old_pw), ("DEC", old_pw)):
                rows = source.get(pid, {}).get(arm, [])
                if sorted(r["tape"] for r in rows) != ["left", "right"]:
                    raise SystemExit(f"fork {name} {pid}: {arm} lacks a left and a right session")
                arms[arm][pid] = sorted(rows, key=lambda r: r["tape"])
        counts = {arm: {c: sum(r["class"] == c for p in usable for r in per[p]) for c in fork_score.CLASSES}
                  | {"sessions": sum(len(per[p]) for p in usable),
                     "committed_side": {s: sum(r["committed_side"] == s for p in usable for r in per[p])
                                        for s in ("left", "right", None)}}
                  for arm, per in arms.items()}
        paired = {}
        for measure in ("followed", "premature", "wrong edge", "no change"):
            values = {arm: [share(per[p], measure) for p in usable] for arm, per in arms.items()}
            paired[measure] = {f"{a}-{b}": score3.paired(values[a], values[b]) for a, b in FORK_PAIRS}
        out["judges"][name] = {"worlds": len(usable), "counts": counts, "paired": paired}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    base = ROOT / "output/landmark_director_exports"
    parser.add_argument("--chain", type=Path, default=base / "chain")
    parser.add_argument("--fork", type=Path, default=base / "fork")
    parser.add_argument("--chain-history", type=Path, default=CHAIN_HISTORY)
    parser.add_argument("--fork-history", type=Path, default=FORK_HISTORY)
    parser.add_argument("--out", type=Path, default=base / "comparison.json")
    args = parser.parse_args()
    result = {"chain": chain(args.chain, args.chain_history), "fork": fork(args.fork, args.fork_history)}
    args.out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    for study, pairs, measures in (("chain", CHAIN_PAIRS, ("premature", "grounded", "all_committed", "all_grounded")),
                                   ("fork", FORK_PAIRS, ("followed", "premature", "wrong edge", "no change"))):
        for name in JUDGE_SETS:
            block = result[study]["judges"][name]
            print(f"== {study} / {name} ({block['worlds']} worlds)")
            for arm, c in block["counts"].items():
                print(f"  {arm}: {json.dumps(c, default=str)}")
            for measure in measures:
                for pair, st in block["paired"][measure].items():
                    print(f"  {measure:13s} {pair}: {st['mean_difference']:+.3f} {st['bootstrap_95']} "
                          f"p={st['sign_flip_p']:.3g} ({st['first_higher']}/{st['second_higher']}/{st['tied']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
