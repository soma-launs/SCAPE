#!/usr/bin/env python3
"""Summarize chain completion from the existing blinded edge verdicts.

Descriptive follow-up analysis, added 2026-10-14; no new runs or judgments.
Both repetitions retain every planned edge, including unentered scenes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("OBS", "CLK", "DEC")
CLASSES = {"grounded", "premature", "undecided", "missed", "unmet", "unreached"}


def summarize(directories: list[Path], manifest: Path) -> dict:
    out = {"analysis": "descriptive session-level follow-up", "sources": [],
           "by_arm": {arm: {"sessions": 0, "all_edges_committed": 0,
                            "all_edges_grounded": 0} for arm in ARMS}, "sessions": []}
    worlds = json.loads(manifest.read_text())
    out["world_manifest"] = {"path": str(manifest),
                             "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    world_ids = None
    edge_paths = {}
    for repetition, directory in enumerate(directories, 1):
        path = directory / "results.json"
        raw = path.read_bytes()
        results = json.loads(raw)
        per_world = results["majority"]["per_world"]
        ids = set(per_world)
        if ids != set(worlds) or (world_ids is not None and ids != world_ids):
            raise ValueError("World sets differ between results, manifest, or repetitions")
        world_ids = ids
        out["sources"].append({"repetition": repetition, "path": str(path),
                               "sha256": hashlib.sha256(raw).hexdigest()})
        for world in sorted(ids):
            expected = [(e["source"], e["target"]) for e in worlds[world]["planned_edges"]]
            if not expected or (world in edge_paths and expected != edge_paths[world]):
                raise ValueError(f"Empty or changed planned path: {world}")
            edge_paths[world] = expected
            for arm in ARMS:
                edges = per_world[world][arm]
                if [(e["source"], e["target"]) for e in edges] != expected:
                    raise ValueError(f"Missing or reordered edges: {world}/{arm}")
                if any(e["class"] not in CLASSES for e in edges):
                    raise ValueError(f"Unexpected class: {world}/{arm}")
                if any(("commit_chunk" in e) != (e["class"] in
                       {"grounded", "premature", "undecided"}) for e in edges):
                    raise ValueError(f"Commit/verdict mismatch: {world}/{arm}")
                row = {"repetition": repetition, "world": world, "arm": arm,
                       "planned_edges": len(expected),
                       "all_edges_committed": all("commit_chunk" in e for e in edges),
                       "all_edges_grounded": all(e["class"] == "grounded" for e in edges)}
                out["sessions"].append(row)
                tally = out["by_arm"][arm]
                tally["sessions"] += 1
                for metric in ("all_edges_committed", "all_edges_grounded"):
                    tally[metric] += int(row[metric])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rep1", type=Path, default=HERE / "data")
    parser.add_argument("--rep2", type=Path, default=HERE / "data_rep2")
    parser.add_argument("--worlds", type=Path, default=HERE / "data" / "worlds.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize([args.rep1, args.rep2], args.worlds)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["by_arm"], indent=2))
