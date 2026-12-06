#!/usr/bin/env python3
"""How a timer at other cut times would have fared (PROTOCOL.md change log, 2026-10-11).

    python research/observer_v4_study/timer_curve.py packets
    python research/observer_v3_study/judge3.py MODEL --data output/observer_v4_study/timer_curve   (x3)
    python research/observer_v4_study/timer_curve.py score

The timer arm cut every scene at 46 s, so it says nothing about a timer set
elsewhere. The SCAPE (DEC) sessions keep a scene running until the check
passes, so they show where the player stood at any scene time before that.
`packets` takes, for every case of both runs and every scene time T in GRID
at which the scene was still running, the first frame of the scene and the
frame at T. The judges answer the same position scale as for commits.

`score` estimates, for each T, the share of cases in which the player had
reached the exit landmark by T: a frame judged arrived or passed at T, or a
commit before T that the judges called grounded (arrival is taken to last).
Cases cut before T on a premature commit are unknown and give the bounds.
Cases whose scene was not running for T seconds within the session are left
out, and their number is reported.
"""

from __future__ import annotations

import argparse
import json
import random
import secrets
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "deployed_transition_study"))
sys.path.insert(0, str(ROOT / "research" / "observer_v3_study"))

import score  # noqa: E402
from build_packets import frame, save_image, visits  # noqa: E402
from scape_gateway.landmarks import ARRIVED  # noqa: E402

RUNS = {"run1": ROOT / "output" / "observer_v4_study", "run2": ROOT / "output" / "observer_v4_study_rep2"}
OUT = ROOT / "output" / "observer_v4_study" / "timer_curve"
ARM = "DEC"
GRID = (30, 46, 60, 90, 120, 180)
SECONDS = 240.0
JUDGES = ("google_gemini-3.1-pro-preview", "openai_gpt-5.6-sol", "anthropic_claude-sonnet-5.5")
KNOWN_AFTER_CUT = {"grounded": (1.0, 1.0), "premature": (0.0, 1.0), "undecided": (0.0, 1.0)}


def cases(runs=RUNS):
    """Every planned edge of every DEC session: the start of its scene, its commit, its class."""
    for run, root in runs.items():
        worlds = json.loads((root / "worlds.json").read_text(encoding="utf-8"))
        classes = json.loads((root / "results.json").read_text(encoding="utf-8"))["majority"]["per_world"]
        for premise_id in sorted(worlds):
            run_dir = root / "runs" / f"{premise_id}_{ARM}"
            summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            rows = [json.loads(line) for line in (run_dir / "story.jsonl").read_text(encoding="utf-8").splitlines()]
            rows = [row for row in rows if row["t"] <= SECONDS]
            stays = {stay["node"]: stay for stay in reversed(visits(rows))}
            when = {row["chunk_id"]: row["t"] for row in rows}
            for edge, verdict in zip(worlds[premise_id]["planned_edges"], classes[premise_id][ARM]):
                assert (edge["source"], edge["target"]) == (verdict["source"], verdict["target"])
                stay = stays.get(edge["source"])
                commit = next((c for c in summary["commits"] if c["source_node_id"] == edge["source"]
                               and c["target_node_id"] == edge["target"]
                               and c["applied_before_chunk"] in when), None)
                yield {"run": run, "premise_id": premise_id, "run_dir": run_dir, "edge": edge, "rows": rows,
                       "start_chunk": stay["first"] if stay else None,
                       "start_t": when[stay["first"]] if stay else None,
                       "cut_t": when[commit["applied_before_chunk"]] if commit else None,
                       "class": verdict["class"], "end_t": rows[-1]["t"] if rows else 0.0}


def state_at(case: dict, seconds: int) -> tuple[str, int | None]:
    """("frame", chunk) | ("cut", None) | ("out", None) for a case at scene time `seconds`."""
    if case["start_t"] is None:
        return "out", None
    at = case["start_t"] + seconds
    if case["cut_t"] is not None and case["cut_t"] <= at:
        return "cut", None
    if at > case["end_t"]:
        return "out", None
    chunk = max(row["chunk_id"] for row in case["rows"] if row["t"] <= at)
    return "frame", chunk


def build() -> int:
    packets_file = OUT / "packets" / "packets.jsonl"
    if packets_file.exists():
        raise SystemExit(f"{packets_file} exists; packets are built once")
    (OUT / "packets" / "images").mkdir(parents=True, exist_ok=True)
    packets = []
    for case in cases():
        for seconds in GRID:
            kind, chunk = state_at(case, seconds)
            if kind != "frame":
                continue
            edge = case["edge"]
            packets.append({
                "type": "T", "mark": {"landmark": edge["landmark"], "kind": edge.get("landmark_kind") or "reach"},
                "sources": [frame(case["run_dir"], case["start_chunk"], last=False),
                            frame(case["run_dir"], chunk, last=True)],
                "key": {"run": case["run"], "premise_id": case["premise_id"], "source": edge["source"],
                        "target": edge["target"], "seconds": seconds, "chunk": chunk}})
    random.Random(secrets.randbits(64)).shuffle(packets)
    with packets_file.open("w", encoding="utf-8") as fh:
        for packet in packets:
            packet["id"] = secrets.token_hex(8)
            packet["images"] = []
            for letter, source in zip("ab", packet.pop("sources")):
                name = f"{packet['id']}_{letter}.jpg"
                save_image(Path(source), OUT / "packets" / "images" / name)
                packet["images"].append(name)
            fh.write(json.dumps(packet, ensure_ascii=False) + "\n")
    print(len(packets), "packets", dict(Counter(p["key"]["seconds"] for p in packets)), "->", OUT)
    return 0


def tally(runs=RUNS, output=OUT) -> int:
    packets = [json.loads(line) for line in (output / "packets" / "packets.jsonl").read_text(encoding="utf-8").splitlines()]
    answers = [score.first_answers(output / "packets" / f"answers-{judge}.jsonl") for judge in JUDGES]
    arrived = {}
    for packet in packets:
        votes = [a[packet["id"]]["position"] in ARRIVED for a in answers
                 if a.get(packet["id"], {}).get("status") == "ok" and "position" in a[packet["id"]]]
        key = packet["key"]
        arrived[key["run"], key["premise_id"], key["source"], key["seconds"]] = (
            None if sum(votes) * 2 == len(votes) else sum(votes) * 2 > len(votes))
    rng = random.Random(20261011)
    out = {"grid": list(GRID), "arm": ARM, "by_seconds": {}}
    for seconds in GRID:
        per_world: dict[str, list[tuple[float, float]]] = {}
        counts: Counter = Counter()
        for case in cases(runs):
            kind, _chunk = state_at(case, seconds)
            if kind == "out":
                counts["left out"] += 1
                continue
            if kind == "cut":
                known = KNOWN_AFTER_CUT[case["class"]]
                counts["cut before, grounded" if case["class"] == "grounded" else "cut before, not grounded"] += 1
            else:
                verdict = arrived[case["run"], case["premise_id"], case["edge"]["source"], seconds]
                known = (0.0, 1.0) if verdict is None else (1.0, 1.0) if verdict else (0.0, 0.0)
                counts["judged arrived" if verdict else "judged tie" if verdict is None else "judged not arrived"] += 1
            per_world.setdefault(case["premise_id"], []).append(known)
        cases_in = sum(len(v) for v in per_world.values())
        low = sum(lo for v in per_world.values() for lo, _hi in v)
        high = sum(hi for v in per_world.values() for _lo, hi in v)
        worlds = sorted(per_world)
        means = [sum(lo for lo, _ in per_world[w]) / len(per_world[w]) for w in worlds]
        boots = sorted(sum(rng.choice(means) for _ in means) / len(means) for _ in range(10000))
        row = {
            "cases": cases_in, "left_out": counts["left out"], "counts": dict(counts),
            "arrived_low": low, "arrived_high": high,
            "share_low": round(low / cases_in, 4), "share_high": round(high / cases_in, 4),
            "world_mean_low": round(sum(means) / len(means), 4), "worlds": len(worlds),
            "bootstrap_95": [round(boots[249], 4), round(boots[9749], 4)]}
        out["by_seconds"][seconds] = row
        print(f"T={seconds:3d}s  cases {cases_in:3d} (left out {row['left_out']:2d})  arrived by T: "
              f"{low:.0f}-{high:.0f}  share {row['share_low']:.3f}-{row['share_high']:.3f}  "
              f"world mean {row['world_mean_low']:.3f} {row['bootstrap_95']}  {dict(counts)}")
    (output / "curve.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("packets", "score"))
    parser.add_argument("--rep1", type=Path, default=RUNS["run1"], help="score: first repetition directory")
    parser.add_argument("--rep2", type=Path, default=RUNS["run2"], help="score: second repetition directory")
    parser.add_argument("--out", type=Path, default=OUT, help="score: directory containing timer packets")
    args = parser.parse_args()
    raise SystemExit(build() if args.step == "packets" else tally({"run1": args.rep1, "run2": args.rep2}, args.out))
