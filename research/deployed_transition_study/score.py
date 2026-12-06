#!/usr/bin/env python3
"""Score the study from runs, packets and judge answers (PROTOCOL.md sections 6-7).

    python research/deployed_transition_study/score.py --j1 MODEL [--j2 MODEL] [--data DIR]

Writes DATA/results.json and prints the tables. Every planned edge of every
world appears once per arm; nothing is dropped for being failed, unreached or
undecided.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from build_packets import ANALYSIS_SECONDS, visits

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("OBS", "CLK")
CLASSES = ("grounded", "premature", "undecided", "missed", "unmet", "unreached")
SEED, RESAMPLES = 20261006, 10_000
BIN_SECONDS = 30


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def first_answers(path: Path) -> dict[str, dict]:
    answers: dict[str, dict] = {}
    for answer in read_jsonl(path):
        answers.setdefault(answer["id"], answer)
    return answers


def verdict(answers: dict, packet: dict | None, field: str) -> str:
    """yes / no / unsure / invalid / unasked for one packet and question."""
    if packet is None:
        return "unasked"
    answer = answers.get(packet["id"])
    if answer is None:
        return "unasked"
    return answer[field] if answer.get("status") == "ok" and field in answer else "invalid"


def load_run(data: Path, premise_id: str, arm: str) -> dict | None:
    run_dir = data / "runs" / f"{premise_id}_{arm}"
    if not (run_dir / "run.json").exists():
        return None
    rows = [row for row in read_jsonl(run_dir / "story.jsonl") if row["t"] <= ANALYSIS_SECONDS]
    return {"summary": json.loads((run_dir / "run.json").read_text(encoding="utf-8")), "rows": rows,
            "name": run_dir.name, "time": {row["chunk_id"]: row["t"] for row in rows}}


def time_of(run: dict, chunk: int) -> float:
    """Arrival time of a chunk, or of the next one received if the client dropped it."""
    return next(row["t"] for row in run["rows"] if row["chunk_id"] >= chunk)


def classify(edge: dict, run: dict | None, packets: list[dict], judge: dict, grid_judge: dict) -> dict:
    """One planned edge in one run. `judge` decides the commit packet, `grid_judge` the grid."""
    out = {"source": edge["source"], "target": edge["target"], "mode": edge.get("transition_mode")}
    if run is None or not run["rows"]:
        return {**out, "class": "unreached", "why": "no valid session"}
    stay = next((v for v in visits(run["rows"]) if v["node"] == edge["source"]), None)
    if stay is None:
        return {**out, "class": "unreached", "why": "source scene never entered"}
    mine = [p for p in packets if p["key"]["run"] == run["name"] and p["key"].get("source") == edge["source"]]
    grid = sorted((p for p in mine if p["type"] == "G"), key=lambda p: p["key"]["chunk"])
    grid_yes = [p["key"]["chunk"] for p in grid if verdict(grid_judge, p, "goal") == "yes"]
    last_chunk = run["rows"][-1]["chunk_id"]
    commit = next((c for c in run["summary"]["commits"]
                   if c["source_node_id"] == edge["source"] and c["target_node_id"] == edge["target"]
                   and c["applied_before_chunk"] is not None and c["applied_before_chunk"] <= last_chunk), None)
    out |= {"entered_chunk": stay["first"], "grid_packets": len(grid), "first_grid_yes": grid_yes[0] if grid_yes else None}
    if commit is None:
        return {**out, "class": "missed" if grid_yes else "unmet"}
    chunk = commit["applied_before_chunk"]
    packet = next((p for p in mine if p["type"] == "C" and p["key"]["request_id"] == commit["request_id"]), None)
    answer = verdict(judge, packet, "goal")
    out |= {
        "class": {"yes": "grounded", "no": "premature"}.get(answer, "undecided"), "commit_answer": answer,
        "commit_chunk": chunk, "source_of_decision": commit["request_id"].split("-")[0],
        "scene_seconds_at_commit": round(time_of(run, chunk) - run["time"][stay["first"]], 2),
    }
    if grid_yes and grid_yes[0] < chunk:
        out["delay_seconds"] = round(time_of(run, chunk) - run["time"][grid_yes[0]], 2)
    for offset in (4, 8):
        kept = next((p for p in packets if p["type"] == "P" and p["key"]["run"] == run["name"]
                     and p["key"]["chunk"] == chunk + offset and p["key"]["target"] == edge["target"]), None)
        out[f"persist_{offset}"] = verdict(judge, kept, "shows")
    return out


def paired(obs: list[float], clk: list[float]) -> dict:
    """World-level OBS - CLK: mean, bootstrap 95% interval, exact two-sided sign-flip p."""
    diffs = [a - b for a, b in zip(obs, clk)]
    n = len(diffs)
    mean = sum(diffs) / n
    rng = random.Random(SEED)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(RESAMPLES))
    extreme = sum(abs(sum(s * d for s, d in zip(signs, diffs))) >= abs(sum(diffs)) - 1e-12
                  for signs in itertools.product((1, -1), repeat=n))
    return {"n_worlds": n, "obs_mean": round(sum(obs) / n, 4), "clk_mean": round(sum(clk) / n, 4),
            "mean_difference": round(mean, 4),
            "bootstrap_95": [round(means[int(0.025 * RESAMPLES)], 4), round(means[int(0.975 * RESAMPLES) - 1], 4)],
            "sign_flip_p": round(extreme / 2 ** n, 5),
            "worlds_obs_higher": sum(d > 0 for d in diffs), "worlds_clk_higher": sum(d < 0 for d in diffs),
            "worlds_tied": sum(d == 0 for d in diffs)}


def kappa(pairs: list[tuple[str, str]]) -> dict:
    n = len(pairs)
    if not n:
        return {"n": 0}
    agree = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(left[label] * right[label] for label in left) / n ** 2
    return {"n": n, "agreement": round(agree, 4),
            "kappa": round((agree - chance) / (1 - chance), 4) if chance < 1 else None,
            "table": {f"{a}/{b}": count for (a, b), count in sorted(Counter(pairs).items())}}


def rate(values: list[str]) -> dict:
    asked = [value for value in values if value != "unasked"]
    return {"yes": asked.count("yes"), "n": len(asked), "unasked": len(values) - len(asked),
            "rate": round(asked.count("yes") / len(asked), 4) if asked else None}


def spread(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    quartiles = statistics.quantiles(ordered, n=4, method="inclusive") if len(ordered) > 1 else [ordered[0]] * 3
    return {"n": len(ordered), "median": round(quartiles[1], 2), "q1": round(quartiles[0], 2),
            "q3": round(quartiles[2], 2), "min": ordered[0], "max": ordered[-1]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--j1", required=True)
    parser.add_argument("--j2")
    parser.add_argument("--data", type=Path, default=ROOT / "output" / "deployed_transition_study")
    args = parser.parse_args()
    data = args.data
    worlds = json.loads((data / "worlds.json").read_text(encoding="utf-8"))
    packets = read_jsonl(data / "packets" / "packets.jsonl")
    judges = {"J1": first_answers(data / "packets" / f"answers-{args.j1.replace('/', '_')}.jsonl")}
    if args.j2:
        judges["J2"] = first_answers(data / "packets" / f"answers-{args.j2.replace('/', '_')}.jsonl")
    runs = {(pid, arm): load_run(data, pid, arm) for pid in worlds for arm in ARMS}
    results: dict = {"judges": {"J1": args.j1, "J2": args.j2}, "analysis_seconds": ANALYSIS_SECONDS}

    # Sessions as recorded.
    results["sessions"] = {}
    for arm in ARMS:
        mine = [run for (pid, a), run in runs.items() if a == arm]
        valid = [run for run in mine if run and run["rows"]]
        results["sessions"][arm] = {
            "planned": len(mine), "with_frames": len(valid),
            "repeated": sum(bool(run and run["summary"].get("attempt") == 2) for run in mine),
            "analysed_seconds": spread([run["rows"][-1]["t"] for run in valid]),
            "missing_chunks_total": sum(run["summary"]["missing_chunks"] or 0 for run in valid),
            "received_fps": spread([run["summary"]["received_fps"] for run in valid]),
            "chunk_ms": spread([row["chunk_ms"] for run in valid for row in run["rows"] if row.get("chunk_ms")]),
        }

    # Planned edges, classified by each judge. The grid is judged by J1 only.
    for name, judge in judges.items():
        edges = {(pid, arm): [classify(edge, runs[pid, arm], packets, judge, judges["J1"])
                              for edge in worlds[pid]["planned_edges"]] for pid in worlds for arm in ARMS}
        block = {"per_world": {}, "by_arm": {}}
        score = {arm: [] for arm in ARMS}
        for pid in sorted(worlds):
            block["per_world"][pid] = {}
            for arm in ARMS:
                planned = edges[pid, arm]
                grounded = sum(edge["class"] == "grounded" for edge in planned)
                score[arm].append(grounded / len(planned) if planned else 0.0)
                block["per_world"][pid][arm] = {"grounded": grounded, "planned": len(planned), "edges": planned}
        for arm in ARMS:
            flat = [edge for pid in worlds for edge in edges[pid, arm]]
            counts = Counter(edge["class"] for edge in flat)
            confirmed = [edge for edge in flat if "commit_chunk" in edge]
            block["by_arm"][arm] = {
                "planned": len(flat), **{label: counts.get(label, 0) for label in CLASSES},
                "confirmed": len(confirmed),
                "grounded_of_confirmed": round(counts["grounded"] / len(confirmed), 4) if confirmed else None,
                "decision_sources": dict(Counter(edge["source_of_decision"] for edge in confirmed)),
                "scene_seconds_at_commit": spread([edge["scene_seconds_at_commit"] for edge in confirmed]),
                "delay_seconds": spread([edge["delay_seconds"] for edge in confirmed if "delay_seconds" in edge]),
                "confirmed_without_earlier_grid_yes": sum("delay_seconds" not in edge for edge in confirmed),
                "persist_4": rate([edge["persist_4"] for edge in confirmed]),
                "persist_8": rate([edge["persist_8"] for edge in confirmed]),
            }
        block["primary"] = paired(score["OBS"], score["CLK"])
        results[name] = block

    # Coherence of the picture, from J1's grid answers.
    coherence = {arm: {} for arm in ARMS}
    per_world = {arm: {} for arm in ARMS}
    for packet in (p for p in packets if p["type"] == "G"):
        key = packet["key"]
        run = runs.get((key["premise_id"], key["arm"]))
        if run is None or key["chunk"] not in run["time"]:
            continue
        answer = verdict(judges["J1"], packet, "coherent")
        start = int(run["time"][key["chunk"]] // BIN_SECONDS) * BIN_SECONDS
        coherence[key["arm"]].setdefault(f"{start}-{start + BIN_SECONDS}", []).append(answer)
        per_world[key["arm"]].setdefault(key["premise_id"], []).append(answer)
    results["coherence"] = {arm: {span: rate(values) for span, values in sorted(coherence[arm].items(),
                                                                               key=lambda kv: int(kv[0].split("-")[0]))}
                            for arm in ARMS}
    both = sorted(set(per_world["OBS"]) & set(per_world["CLK"]))
    if both:
        results["coherence"]["paired"] = paired(*[[rate(per_world[arm][pid])["rate"] or 0.0 for pid in both]
                                                  for arm in ARMS])

    # Agreement between the two judges where both answered.
    if "J2" in judges:
        results["agreement"] = {}
        for kind, field in (("C", "goal"), ("P", "shows")):
            answers = [(verdict(judges["J1"], p, field), verdict(judges["J2"], p, field))
                       for p in packets if p["type"] == kind]
            usable = [pair for pair in answers if not {"invalid", "unasked"} & set(pair)]
            results["agreement"][kind] = {**kappa(usable), "not_usable": len(answers) - len(usable)}
    results["judge_answers"] = {name: dict(Counter(a.get("status") for a in judge.values()))
                                for name, judge in judges.items()}

    (data / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    for name in judges:
        print(f"\n== {name} ({results['judges'][name]}) ==")
        for arm in ARMS:
            row = results[name]["by_arm"][arm]
            print(arm, {label: row[label] for label in ("planned", "confirmed", *CLASSES)},
                  "grounded/confirmed", row["grounded_of_confirmed"])
            print("   commit scene s", row["scene_seconds_at_commit"], "| delay s", row["delay_seconds"],
                  "| persist+4", row["persist_4"], "+8", row["persist_8"], "| sources", row["decision_sources"])
        print("primary (grounded/planned, world level)", results[name]["primary"])
    print("\nsessions", json.dumps(results["sessions"]))
    print("coherence", json.dumps(results["coherence"]))
    if "agreement" in results:
        print("agreement", json.dumps(results["agreement"]))
    print("judge answers", results["judge_answers"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
