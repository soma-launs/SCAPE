#!/usr/bin/env python3
"""Index the fork of each created world and name the exit landmarks.

    .venv/Scripts/python.exe research/branch_study/prepare.py DATA_DIR PREMISES.json

For every world in DATA_DIR/worlds.json this replaces "planned_edges" (the
linear chain the earlier studies used) with "fork": the outgoing edges of the
start scene, each tagged with the side ("left" or "right") the premise gives
it. A side is matched when every word of the premise's keyword for that side
appears in the edge's hint. A world whose start scene does not have exactly one edge per side
is marked "usable": false with the reason. Exit landmarks are named by the
system's own authoring step (scape_gateway.landmarks.author_landmarks) and
written into the world export, as in the earlier studies.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scape_gateway.landmarks import author_landmarks, landmarks_of  # noqa: E402
from scape_gateway.worlds import convert_export  # noqa: E402

QWEN = "qwen.qwen3-vl-235b-a22b"


def main(data: Path, premises_file: Path) -> int:
    premises = {p["id"]: p for p in json.loads(premises_file.read_text(encoding="utf-8"))}
    client = boto3.client("bedrock-runtime", region_name="us-east-1")
    index = json.loads((data / "worlds.json").read_text(encoding="utf-8"))
    for premise_id in sorted(index):
        path = data / "worlds" / f"{premise_id}.json"
        export = json.loads(path.read_text(encoding="utf-8"))
        author_landmarks(export, client.converse, QWEN)
        path.write_text(json.dumps(export), encoding="utf-8")
        marks = landmarks_of(export)
        story_graph, _images = convert_export(json.loads(json.dumps(export)))
        start = export["graph"]["active_scene_id"]
        triggers = export["graph"]["scenes"][start].get("transition_triggers") or []
        edge_ids = [edge["id"] for edge in story_graph["edges"] if edge["source"] == start]
        premise, fork, reason = premises[premise_id], [], None
        if len(triggers) != 2 or len(edge_ids) != 2:
            reason = f"start scene has {len(triggers)} edges"
        for trigger, edge_id in zip(triggers, edge_ids):
            hint = trigger["condition"].lower()
            sides = [side for side in ("left", "right")
                     if all(word in hint for word in premise[side].lower().split())]
            if len(sides) != 1:  # the generator worded the exit differently: go by "left"/"right"
                sides = [side for side in ("left", "right") if side in hint.split() or f"{side}." in hint]
            mark = marks.get(edge_id) or {}
            fork.append({"edge_id": edge_id, "source": start, "target": trigger["next_scene_id"],
                         "condition": trigger["condition"], "side": sides[0] if len(sides) == 1 else None,
                         "landmark": mark.get("landmark"), "landmark_kind": mark.get("kind")})
        if reason is None and sorted(str(edge["side"]) for edge in fork) != ["left", "right"]:
            reason = "the two edges do not map to one side each"
        if reason is None and not all(edge["landmark"] for edge in fork):
            reason = "an edge has no landmark"
        index[premise_id]["fork"] = fork
        index[premise_id]["usable"] = reason is None
        index[premise_id]["unusable_reason"] = reason
        index[premise_id].pop("planned_edges", None)
        print(premise_id, "usable" if reason is None else f"UNUSABLE ({reason})")
        for edge in fork:
            print(f"   {edge['side']!s:5s} {edge['condition'][:60]:60s} -> {edge['landmark']} ({edge['landmark_kind']})")
    (data / "worlds.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
