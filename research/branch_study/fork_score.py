#!/usr/bin/env python3
"""Score the fork sessions.

    python research/branch_study/fork_score.py --data DIR [--arms DEC,OBS]

A session is one world, one controller and one tape (the player turns to the
left or to the right exit and walks). With the three judges' majority on the
decisive frame (fork_packets.py) every session falls into one class:

  followed     the edge on the tape's side was committed with the player at
               its exit landmark (arrived or passed)
  premature    the edge on the tape's side was committed before the player
               was at its landmark
  wrong edge   the other edge was committed
  no change    no edge was committed within the session

For "wrong edge" and "no change" the judgment of the other landmark tells
whether the picture had the player at the tape-side exit, at the other exit,
or at neither. The primary measure is the share of sessions that are
"followed", compared between controllers over worlds (a world's value is the
mean of its two tapes) with a bootstrap interval and an exact sign-flip test.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "deployed_transition_study"))
sys.path.insert(0, str(ROOT / "research" / "observer_v3_study"))

import score  # noqa: E402
import score3  # noqa: E402
from scape_gateway.landmarks import ARRIVED  # noqa: E402

JUDGES = ("google_gemini-3.1-pro-preview", "openai_gpt-5.6-sol", "anthropic_claude-sonnet-5.5")
CLASSES = ("followed", "premature", "wrong edge", "no change", "undecided")


def verdicts(data: Path, judges: tuple[str, ...]) -> dict[tuple, bool | None]:
    """(run, edge side) -> the player is at that edge's landmark, by majority."""
    packets = [json.loads(line) for line in (data / "packets" / "packets.jsonl").read_text(encoding="utf-8").splitlines()]
    answers = [score.first_answers(data / "packets" / f"answers-{judge}.jsonl") for judge in judges]
    out = {}
    for packet in packets:
        votes = [a[packet["id"]]["position"] in ARRIVED for a in answers
                 if a.get(packet["id"], {}).get("status") == "ok" and "position" in a[packet["id"]]]
        at = None if sum(votes) * 2 == len(votes) else sum(votes) * 2 > len(votes)
        out[packet["key"]["run"], packet["key"]["edge_side"]] = at
    return out


def classify(data: Path, at: dict[tuple, bool | None], arms: list[str], *,
             keep_unknown: bool = False) -> dict[str, dict[str, list[dict]]]:
    worlds = json.loads((data / "worlds.json").read_text(encoding="utf-8"))
    per_world: dict[str, dict[str, list[dict]]] = {}
    for premise_id in sorted(p for p in worlds if worlds[p].get("usable")):
        side_of = {edge["target"]: edge["side"] for edge in worlds[premise_id]["fork"]}
        for arm in arms:
            for letter, tape in (("L", "left"), ("R", "right")):
                run = f"{premise_id}_{arm}_{letter}"
                run_file = data / "runs" / run / "run.json"
                if not run_file.exists():
                    continue
                summary = json.loads(run_file.read_text(encoding="utf-8"))
                start = worlds[premise_id]["start_scene"]
                commit = next((c for c in summary["commits"] if c["source_node_id"] == start), None)
                other = "right" if tape == "left" else "left"
                row = {"run": run, "tape": tape, "at_tape_side": at.get((run, tape)), "at_other_side": at.get((run, other)),
                       "committed_side": side_of.get(commit["target_node_id"]) if commit else None,
                       "commit_chunk": commit["applied_before_chunk"] if commit else None}
                if commit is None:
                    row["class"] = "no change"
                elif row["committed_side"] != tape:
                    row["class"] = "wrong edge"
                elif keep_unknown and row["at_tape_side"] is None:
                    row["class"] = "undecided"
                else:
                    row["class"] = "followed" if row["at_tape_side"] else "premature"
                per_world.setdefault(premise_id, {}).setdefault(arm, []).append(row)
    return per_world


def report(per_world: dict, arms: list[str]) -> dict:
    out = {"by_arm": {}, "paired": {}}
    for arm in arms:
        rows = [row for world in per_world.values() for row in world.get(arm, [])]
        counts = Counter(row["class"] for row in rows)
        detail = Counter()
        for row in rows:
            if row["class"] in ("wrong edge", "no change"):
                where = ("at tape-side exit" if row["at_tape_side"] else
                         "at other exit" if row["at_other_side"] else "at neither exit")
                detail[f"{row['class']}, {where}"] += 1
        out["by_arm"][arm] = {"sessions": len(rows), **{c: counts.get(c, 0) for c in CLASSES}, "detail": dict(detail),
                              "by_tape": {tape: dict(Counter(r["class"] for r in rows if r["tape"] == tape))
                                          for tape in ("left", "right")},
                              "committed_side": dict(Counter(str(r["committed_side"]) for r in rows))}
    complete = [w for w in sorted(per_world) if all(len(per_world[w].get(arm, [])) == 2 for arm in arms)]
    out["worlds_compared"] = len(complete)
    for name in ("followed", "wrong edge", "premature", "no change"):
        share = {arm: [Fraction(sum(r["class"] == name for r in per_world[w][arm]), 2) for w in complete] for arm in arms}
        if len(arms) >= 2 and complete:
            out["paired"][name] = {f"{a}-{b}": score3.paired(share[a], share[b])
                                   for i, a in enumerate(arms) for b in arms[i + 1:]}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--arms", default="DEC,OBS")
    parser.add_argument("--keep-unknown", action="store_true",
                        help="keep a missing or tied arrival verdict distinct from premature")
    args = parser.parse_args()
    arms = args.arms.split(",")
    results = {}
    for name, judges in (("majority", JUDGES), *((f"judge_{i + 1}", (j,)) for i, j in enumerate(JUDGES))):
        per_world = classify(args.data, verdicts(args.data, judges), arms, keep_unknown=args.keep_unknown)
        results[name] = {**report(per_world, arms), "per_world": per_world, "judges": list(judges)}
        print(f"== {name}")
        for arm in arms:
            row = results[name]["by_arm"][arm]
            print(f"  {arm} sessions {row['sessions']}: " + ", ".join(f"{c} {row[c]}" for c in CLASSES)
                  + f" | committed side {row['committed_side']} | {row['detail']} | {row['by_tape']}")
        for measure, pairs in results[name]["paired"].items():
            for pair, st in pairs.items():
                print(f"  {measure:10s} {pair}: {st['mean_difference']:+.3f} {st['bootstrap_95']} "
                      f"p={st['sign_flip_p']:.3g} ({st['first_higher']}/{st['second_higher']}/{st['tied']})")
    (args.data / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
