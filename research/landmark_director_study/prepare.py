#!/usr/bin/env python3
"""Copy the existing, unmodified evaluation exports into a new LMD run directory.

No service/API calls. Fails if a destination exists or any trigger lacks its
prepared landmark. Writes hashes so deployment can verify the exact inputs.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {"chain": ROOT / "research/observer_v4_study/data",
           "fork": ROOT / "research/branch_study/data",
           "dev": ROOT / "research/branch_study/data_dev"}


def validate_export(pid: str, export: dict, world: dict, kind: str) -> None:
    scenes = export["graph"]["scenes"]
    if set(scenes) != set(world["scenes"]):
        raise ValueError(f"{pid}: scene IDs differ from the study manifest")
    if export["graph"]["active_scene_id"] != world["start_scene"]:
        raise ValueError(f"{pid}: initial scene differs from the study manifest")
    if sorted(export.get("key_images", {})) != sorted(world["key_images"]):
        raise ValueError(f"{pid}: key-image scene IDs differ from the study manifest")
    triggers = {}
    for sid, scene in scenes.items():
        for index, trigger in enumerate(scene.get("transition_triggers") or []):
            eid = str(trigger.get("id") or f"{sid}-{index}")
            if eid in triggers:
                raise ValueError(f"{pid}: duplicate edge ID {eid}")
            if not trigger.get("landmark"):
                raise ValueError(f"{pid}: a trigger lacks a prepared landmark")
            triggers[eid] = (sid, trigger)
    expected = world["planned_edges" if kind == "chain" else "fork"]
    for edge in expected:
        source, trigger = triggers.get(edge["edge_id"], (None, {}))
        actual = (source, trigger.get("next_scene_id"), trigger.get("condition"),
                  trigger.get("landmark"), trigger.get("landmark_kind") or "reach")
        wanted = (edge["source"], edge["target"], edge["condition"],
                  edge["landmark"], edge.get("landmark_kind") or "reach")
        if actual != wanted:
            raise ValueError(f"{pid}: edge {edge['edge_id']} differs from the study manifest")
    if kind != "chain":
        start = world["start_scene"]
        order = [eid for eid, (sid, _) in triggers.items() if sid == start]
        if order != [edge["edge_id"] for edge in expected]:
            raise ValueError(f"{pid}: fork edge order differs from the study manifest")
    # create_worlds.summarise hashes canonical JSON before author_landmarks
    # adds these two fields. Validate that fingerprint as well as the later
    # landmark manifest, so edited images/prompts cannot pass by retaining IDs.
    original = copy.deepcopy(export)
    for scene in original["graph"]["scenes"].values():
        for trigger in scene.get("transition_triggers") or []:
            trigger.pop("landmark", None)
            trigger.pop("landmark_kind", None)
    fingerprints = {hashlib.sha256(json.dumps(candidate, sort_keys=True,
                    separators=(",", ":")).encode()).hexdigest() for candidate in (export, original)}
    if world["export_sha256"] not in fingerprints:
        raise ValueError(f"{pid}: original export fingerprint differs; verify the archive provenance")


def prepare(destination: Path, kind: str, exports_dir: Path | None = None) -> dict:
    source = SOURCES[kind]
    worlds = json.loads((source / "worlds.json").read_text())
    if kind != "chain":
        worlds = {pid: world for pid, world in worlds.items() if world.get("usable")}
    exports_dir = exports_dir or source / "worlds"
    missing = [pid for pid in sorted(worlds) if not (exports_dir / f"{pid}.json").is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} original exports in {exports_dir}: "
                         f"{', '.join(missing[:5])}. Use --exports-dir with the original archive; "
                         "do not regenerate worlds.")
    files = {}
    for pid in sorted(worlds):
        raw = (exports_dir / f"{pid}.json").read_bytes()
        export = json.loads(raw)
        validate_export(pid, export, worlds[pid], kind)
        files[pid] = raw
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "worlds").mkdir()
    (destination / "worlds.json").write_text(json.dumps(worlds, indent=2) + "\n")
    for pid, raw in files.items():
        (destination / "worlds" / f"{pid}.json").write_bytes(raw)
    manifest = {"kind": kind, "source": str(source.relative_to(ROOT)),
                "worlds": len(worlds), "sessions": len(worlds) * (1 if kind == "chain" else 2),
                "exports_sha256": {pid: hashlib.sha256(raw).hexdigest() for pid, raw in files.items()}}
    (destination / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=SOURCES)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--exports-dir", type=Path, help="original prepared world JSON archive")
    args = parser.parse_args()
    try:
        manifest = prepare(args.destination, args.kind, args.exports_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: v for k, v in manifest.items() if k != "exports_sha256"}, indent=2))
