#!/usr/bin/env python3
"""Create the study's worlds from premises.json through the product creation path.

    python research/deployed_transition_study/create_worlds.py BASE_URL --as-user EMAIL

One creation job per premise (POST /api/creation-jobs), polled to the end; the
product decides graph, triggers, cues and key images. A technically failed job
is retried up to twice (PROTOCOL.md section 3). Each export is saved under
DATA/worlds/<premise id>.json and summarised in DATA/worlds.json with its
SHA-256, the converted transition modes and the planned chain of edges.
Re-running skips premises that already have a saved export.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import aiohttp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gateway_smoke import login_as  # noqa: E402
from scape_gateway.worlds import convert_export  # noqa: E402

DATA = ROOT / "output" / "deployed_transition_study"


def planned_chain(export: dict) -> list[dict]:
    """Edges met by following each scene's first transition from the start."""
    scenes = export["graph"]["scenes"]
    story_graph, _images = convert_export(export)
    modes = {edge["id"]: edge["transition_mode"] for edge in story_graph["edges"]}
    by_source = {}
    for edge in story_graph["edges"]:
        by_source.setdefault(edge["source"], edge)
    chain, scene_id, seen = [], export["graph"]["active_scene_id"], set()
    while scene_id in scenes and scene_id not in seen:
        seen.add(scene_id)
        triggers = scenes[scene_id].get("transition_triggers") or []
        if not triggers:
            break
        trigger = triggers[0]
        edge = by_source.get(scene_id)
        chain.append({
            "source": scene_id, "target": trigger["next_scene_id"],
            "condition": trigger["condition"],
            "edge_id": edge["id"] if edge else None,
            "transition_mode": modes.get(edge["id"]) if edge else None,
            "target_summary": scenes.get(trigger["next_scene_id"], {}).get("summary"),
        })
        scene_id = trigger["next_scene_id"]
    return chain


def summarise(premise: dict, world_id: str, export: dict, attempts: int) -> dict:
    canonical = json.dumps(export, sort_keys=True, separators=(",", ":")).encode()
    scenes = export["graph"]["scenes"]
    return {
        "premise_id": premise["id"], "category": premise["category"], "title": premise["title"],
        "world_id": world_id, "creation_attempts": attempts,
        "export_sha256": hashlib.sha256(canonical).hexdigest(),
        "start_scene": export["graph"]["active_scene_id"],
        "scenes": {sid: scene.get("summary") for sid, scene in scenes.items()},
        "key_images": sorted(export.get("key_images", {})),
        "planned_edges": planned_chain(export),
    }


async def create(http, base, auth, premise, tag="dts-v1") -> tuple[str, int]:
    request_id = f"{tag}-{premise['id']}-world"
    body = {"title": premise["title"], "story": premise["story"], "request_id": request_id}
    attempts = 1
    while True:
        async with http.post(f"{base}/api/creation-jobs", headers=auth, json=body) as resp:
            job = await resp.json()
            if resp.status == 409 and (job.get("error") or {}).get("code") == "creation_active":
                await asyncio.sleep(10)
                continue
            if resp.status not in (200, 202):
                raise RuntimeError(f"{premise['id']}: creation refused {resp.status} {job}")
        break
    while True:
        if job["state"] == "done":
            return job["world_id"], attempts
        if job["state"] == "failed":
            if attempts > 2:
                raise RuntimeError(f"{premise['id']}: creation failed three times: {job.get('error')}")
            attempts += 1
            async with http.post(f"{base}/api/creation-jobs/{job['id']}/retry", headers=auth) as resp:
                job = await resp.json()
            continue
        await asyncio.sleep(5)
        async with http.get(f"{base}/api/creation-jobs/{job['id']}", headers=auth) as resp:
            job = await resp.json()


async def main(base: str, email: str, premises_file: Path = HERE / "premises.json",
               data: Path = DATA, tag: str = "dts-v1") -> int:
    premises = json.loads(premises_file.read_text(encoding="utf-8"))
    (data / "worlds").mkdir(parents=True, exist_ok=True)
    index_path = data / "worlds.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as http:
        token = await login_as(http, base, email, None)
        auth = {"Authorization": f"Bearer {token}"}
        for premise in premises:
            path = data / "worlds" / f"{premise['id']}.json"
            if path.exists() and premise["id"] in index:
                print(premise["id"], "exists", index[premise["id"]]["world_id"])
                continue
            started = time.monotonic()
            try:
                world_id, attempts = await create(http, base, auth, premise, tag)
            except RuntimeError as exc:  # creation failed after its retries: report it and go on
                print(premise["id"], "NOT CREATED:", exc, flush=True)
                continue
            async with http.get(f"{base}/api/worlds/{world_id}", headers=auth) as resp:
                saved = await resp.json()
            export = saved.get("world") or saved.get("export") or saved
            path.write_text(json.dumps(export), encoding="utf-8")
            index[premise["id"]] = summarise(premise, world_id, export, attempts)
            index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
            chain = index[premise["id"]]["planned_edges"]
            print(premise["id"], world_id, f"{time.monotonic() - started:.0f}s",
                  f"scenes={len(index[premise['id']]['scenes'])}",
                  f"planned_edges={len(chain)}", [edge["transition_mode"] for edge in chain])
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("--as-user", required=True)
    parser.add_argument("--premises", type=Path, default=HERE / "premises.json")
    parser.add_argument("--data", type=Path, default=DATA, help="output directory (worlds/, worlds.json)")
    parser.add_argument("--tag", default="dts-v1", help="request id prefix; one creation per premise and tag")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.base.rstrip("/"), args.as_user, args.premises, args.data, args.tag)))
