#!/usr/bin/env python3
"""Blinded packets for the fork sessions.

    python research/branch_study/fork_packets.py --data DIR

Every session gets two packets with the same two frames: the first frame of
the start scene, and the decisive frame, which is the last frame before the
first scene change out of the start scene or, if there was none, the last
frame of the session. One packet names the exit landmark of the left edge,
the other that of the right edge. Both are asked the position scale of
scape_gateway/landmarks.py by research/observer_v3_study/judge3.py. The key of
a packet (controller, tape, which edge was taken) is not sent to the judge.
"""

from __future__ import annotations

import argparse
import json
import random
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "deployed_transition_study"))

from build_packets import frame, save_image  # noqa: E402


def decisive(run_dir: Path, world: dict, seconds: float) -> dict | None:
    summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (run_dir / "story.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [row for row in rows if row["t"] <= seconds]
    if not rows:
        return None
    start = world["start_scene"]
    received = {row["chunk_id"] for row in rows}
    commit = next((c for c in summary["commits"] if c["source_node_id"] == start
                   and c["applied_before_chunk"] is not None and c["applied_before_chunk"] - 1 in received), None)
    first = next(row["chunk_id"] for row in rows if row["node"] == start)
    if commit is None:
        last = max(row["chunk_id"] for row in rows if row["node"] == start)
        return {"start": first, "chunk": last, "committed_target": None, "request_id": None}
    return {"start": first, "chunk": commit["applied_before_chunk"] - 1,
            "committed_target": commit["target_node_id"], "request_id": commit["request_id"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=240.0)
    args = parser.parse_args()
    out = args.data / "packets"
    if (out / "packets.jsonl").exists():
        parser.error(f"{out} already holds packets; packets are built once")
    (out / "images").mkdir(parents=True, exist_ok=True)
    worlds = json.loads((args.data / "worlds.json").read_text(encoding="utf-8"))
    packets = []
    for run_dir in sorted((args.data / "runs").iterdir()):
        if "." in run_dir.name or not (run_dir / "run.json").exists():
            continue
        premise_id, arm, letter = run_dir.name.split("_")
        world = worlds[premise_id]
        found = decisive(run_dir, world, args.seconds)
        if found is None:
            print(run_dir.name, "has no frames")
            continue
        for edge in world["fork"]:
            packets.append({
                "type": "F", "mark": {"landmark": edge["landmark"], "kind": edge["landmark_kind"] or "reach"},
                "sources": [frame(run_dir, found["start"], last=False), frame(run_dir, found["chunk"], last=True)],
                "key": {"premise_id": premise_id, "arm": arm, "tape": {"L": "left", "R": "right"}[letter],
                        "run": run_dir.name, "edge_side": edge["side"], "edge_target": edge["target"],
                        "committed_target": found["committed_target"], "chunk": found["chunk"]}})
    random.Random(secrets.randbits(64)).shuffle(packets)
    with (out / "packets.jsonl").open("w", encoding="utf-8") as fh:
        for packet in packets:
            packet["id"] = secrets.token_hex(8)
            packet["images"] = []
            for letter, source in zip("ab", packet.pop("sources")):
                name = f"{packet['id']}_{letter}.jpg"
                save_image(Path(source), out / "images" / name)
                packet["images"].append(name)
            fh.write(json.dumps(packet, ensure_ascii=False) + "\n")
    print(len(packets), "packets ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
