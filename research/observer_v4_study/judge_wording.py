#!/usr/bin/env python3
"""Robustness of the judging wording: ask the commit packets with the free-form goal question.

    python research/observer_v4_study/judge_wording.py MODEL [--data DIR]

Uses the first study's wording (judge.py GOAL: "has the player accomplished
this goal", yes/no/unsure) with the edge's hint instead of the landmark scale.
Answers go to DATA/packets/wording-<model>.jsonl.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "deployed_transition_study"))

import judge  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--data", type=Path, default=ROOT / "output" / "observer_v4_study")
    args = parser.parse_args()
    worlds = json.loads((args.data / "worlds.json").read_text(encoding="utf-8"))
    hints = {(pid, e["source"]): e["condition"] for pid, w in worlds.items() for e in w["planned_edges"]}
    packets_dir = args.data / "packets"
    packets = []
    for line in (packets_dir / "packets.jsonl").read_text(encoding="utf-8").splitlines():
        packet = json.loads(line)
        if packet["type"] == "C":
            packet["type"] = "C"
            packet["question"] = {"condition": hints[packet["key"]["premise_id"], packet["key"]["source"]]}
            packets.append(packet)
    out = packets_dir / f"wording-{args.model.replace('/', '_')}.jsonl"
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    todo = [p for p in packets if p["id"] not in done]
    random.Random(judge.SEED).shuffle(todo)
    key, fixed = judge.api_key(), judge.sampling(args.model)
    with out.open("a", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(8) as pool:
        for record in pool.map(lambda p: judge.ask(key, args.model, p, packets_dir / "images", fixed), todo):
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(args.model, len(todo), "asked ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
