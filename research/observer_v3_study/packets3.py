#!/usr/bin/env python3
"""Blinded packets for the third study (PROTOCOL.md section 4).

    python research/observer_v3_study/packets3.py [--data DIR]

For every planned edge of every run:
  C  the edge was committed: first frame of its source scene, last frame before the cut.
  E  the source scene was entered but the edge was not committed: first frame of
     the scene, last frame of the analysis window.
  P  two frames after a commit (+4 and +8 chunks), for "does this show the destination".
C and E carry the edge's exit landmark and are asked the position scale.
Each line of packets.jsonl holds what the judge sees and, under "key", what it does not.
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

from build_packets import PERSISTENCE_OFFSETS, frame, save_image, scene_text, visits  # noqa: E402

SECONDS = 240.0


def packets_for(run_dir: Path, world: dict, export: dict) -> list[dict]:
    summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (run_dir / "story.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [row for row in rows if row["t"] <= SECONDS]
    if not rows:
        return []
    received = {row["chunk_id"] for row in rows}
    last_chunk = rows[-1]["chunk_id"]
    stays = {stay["node"]: stay for stay in reversed(visits(rows))}  # first visit of each scene
    key = {"premise_id": summary["premise_id"], "arm": summary["arm"], "run": run_dir.name}
    out = []
    for edge in world["planned_edges"]:
        stay = stays.get(edge["source"])
        if stay is None or not edge.get("landmark"):
            continue
        mark = {"landmark": edge["landmark"], "kind": edge.get("landmark_kind") or "reach"}
        base = {**key, "source": edge["source"], "target": edge["target"]}
        commit = next((c for c in summary["commits"]
                       if c["source_node_id"] == edge["source"] and c["target_node_id"] == edge["target"]
                       and c["applied_before_chunk"] is not None and c["applied_before_chunk"] <= last_chunk), None)
        start = frame(run_dir, stay["first"], last=False)
        if commit is None:
            out.append({"type": "E", "mark": mark, "sources": [start, frame(run_dir, stay["last"], last=True)],
                        "key": {**base, "chunk": stay["last"]}})
            continue
        chunk = commit["applied_before_chunk"]
        if chunk - 1 not in received:
            print(f"{run_dir.name}: no frame before the cut at chunk {chunk}")
            continue
        out.append({"type": "C", "mark": mark, "sources": [start, frame(run_dir, chunk - 1, last=True)],
                    "key": {**base, "chunk": chunk, "request_id": commit["request_id"]}})
        for offset in PERSISTENCE_OFFSETS:
            if chunk + offset in received:
                out.append({"type": "P", "question": {"scene": scene_text(export, edge["target"])},
                            "sources": [frame(run_dir, chunk + offset, last=True)],
                            "key": {**base, "chunk": chunk + offset, "offset": offset}})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "output" / "observer_v3_study")
    parser.add_argument("--add-arm", help="append packets for the runs of one arm added later")
    args = parser.parse_args()
    out = args.data / "packets"
    existing = (out / "packets.jsonl").read_text(encoding="utf-8").splitlines() if (out / "packets.jsonl").exists() else []
    if existing and not args.add_arm:
        parser.error(f"{out} already holds packets; packets are built once")
    if args.add_arm and any(json.loads(line)["key"]["arm"] == args.add_arm for line in existing):
        parser.error(f"{out} already holds packets of arm {args.add_arm}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    worlds = json.loads((args.data / "worlds.json").read_text(encoding="utf-8"))
    packets = []
    for run_dir in sorted((args.data / "runs").iterdir()):
        if "." in run_dir.name or not (run_dir / "run.json").exists():
            continue  # a set-aside attempt, or unfinished
        if args.add_arm and not run_dir.name.endswith("_" + args.add_arm):
            continue
        premise_id = run_dir.name.split("_")[0]
        export = json.loads((args.data / "worlds" / f"{premise_id}.json").read_text(encoding="utf-8"))
        packets += packets_for(run_dir, worlds[premise_id], export)
    random.Random(secrets.randbits(64)).shuffle(packets)
    with (out / "packets.jsonl").open("a", encoding="utf-8") as fh:
        for packet in packets:
            packet["id"] = secrets.token_hex(8)
            packet["images"] = []
            for letter, source in zip("ab", packet.pop("sources")):
                name = f"{packet['id']}_{letter}.jpg"
                save_image(Path(source), out / "images" / name)
                packet["images"].append(name)
            fh.write(json.dumps(packet, ensure_ascii=False) + "\n")
    print(len(packets), {kind: sum(p["type"] == kind for p in packets) for kind in "CEP"}, "->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
