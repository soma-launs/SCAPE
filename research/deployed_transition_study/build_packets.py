#!/usr/bin/env python3
"""Turn recorded runs into blinded judging packets (PROTOCOL.md section 5).

    python research/deployed_transition_study/build_packets.py [--runs DIR] [--out DIR]

Reads DATA/worlds.json, the saved exports and every finished run under
DATA/runs. Writes OUT/images/<packet id>_{a,b}.jpg (long edge <= 768) and
OUT/packets.jsonl. Each line holds what the judge is shown ("question",
"images") and, under "key", what it is not shown (run, arm, chunk, edge).
Packet ids are random; judge.py shuffles the order.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import secrets
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output" / "deployed_transition_study"
ANALYSIS_SECONDS = 170.0
GRID_FIRST, GRID_STEP = 3, 4
PERSISTENCE_OFFSETS = (4, 8)
MAX_EDGE = 768


def load_run(run_dir: Path) -> dict:
    rows = [json.loads(line) for line in (run_dir / "story.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [row for row in rows if row["t"] <= ANALYSIS_SECONDS]
    return {"summary": json.loads((run_dir / "run.json").read_text(encoding="utf-8")),
            "rows": rows, "dir": run_dir}


def frame(run_dir: Path, chunk: int, last: bool) -> Path:
    files = sorted(run_dir.glob(f"c{chunk:04d}_*.jpg"))
    if not files:
        raise FileNotFoundError(f"{run_dir.name}: no frames for chunk {chunk}")
    return files[-1] if last else files[0]


def visits(rows: list[dict]) -> list[dict]:
    """Consecutive chunks spent in one scene: [{node, first, last}]."""
    out = []
    for row in rows:
        if out and out[-1]["node"] == row["node"]:
            out[-1]["last"] = row["chunk_id"]
        else:
            out.append({"node": row["node"], "first": row["chunk_id"], "last": row["chunk_id"]})
    return out


def trigger(export: dict, source: str, target: str | None = None) -> dict | None:
    triggers = export["graph"]["scenes"].get(source, {}).get("transition_triggers") or []
    if target is not None:
        triggers = [t for t in triggers if t["next_scene_id"] == target] or triggers
    return triggers[0] if triggers else None


def scene_text(export: dict, scene_id: str) -> str:
    scene = export["graph"]["scenes"][scene_id]
    return f"{scene.get('summary', '').strip()}. {scene.get('world_prompt', '').strip()[:600]}"


def packets_for(run: dict, export: dict) -> list[dict]:
    summary, rows, run_dir = run["summary"], run["rows"], run["dir"]
    key = {"premise_id": summary["premise_id"], "arm": summary["arm"], "run": run_dir.name}
    last_chunk = rows[-1]["chunk_id"]
    received = {row["chunk_id"] for row in rows}  # a chunk the client dropped has no frames
    stays = visits(rows)
    visit_of = {chunk: stay for stay in stays for chunk in range(stay["first"], stay["last"] + 1)}
    out = []

    def add(kind, chunk, images, question, **extra):
        out.append({"type": kind, "question": question, "sources": [str(path) for path in images],
                    "key": {**key, "chunk": chunk, **extra}})

    for stay in stays:
        edge = trigger(export, stay["node"])
        reference = frame(run_dir, stay["first"], last=False)
        for chunk in range(GRID_FIRST, last_chunk + 1, GRID_STEP):
            if visit_of.get(chunk) is not stay or chunk not in received:
                continue
            add("G", chunk, [reference, frame(run_dir, chunk, last=True)],
                {"condition": edge["condition"] if edge else None},
                source=stay["node"], target=edge["next_scene_id"] if edge else None)
    for commit in summary["commits"]:
        chunk = commit["applied_before_chunk"]
        if chunk is None or chunk < 1 or chunk > last_chunk:
            continue
        source, target = commit["source_node_id"], commit["target_node_id"]
        stay = visit_of.get(chunk - 1)
        edge = trigger(export, source, target)
        if stay is None or edge is None or chunk - 1 not in received:
            print(f"{run_dir.name}: no commit packet for {source}->{target} at chunk {chunk}")
            continue
        add("C", chunk, [frame(run_dir, stay["first"], last=False), frame(run_dir, chunk - 1, last=True)],
            {"condition": edge["condition"]}, source=source, target=target,
            request_id=commit["request_id"])
        for offset in PERSISTENCE_OFFSETS:
            if chunk + offset in received:
                add("P", chunk + offset, [frame(run_dir, chunk + offset, last=True)],
                    {"scene": scene_text(export, target)}, source=source, target=target, offset=offset)
    return out


def save_image(source: Path, target: Path) -> None:
    with Image.open(source) as image:
        image = image.convert("RGB")
        image.thumbnail((MAX_EDGE, MAX_EDGE), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    target.write_bytes(buffer.getvalue())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=DATA / "runs")
    parser.add_argument("--worlds", type=Path, default=DATA / "worlds")
    parser.add_argument("--out", type=Path, default=DATA / "packets")
    parser.add_argument("--seconds", type=float, default=ANALYSIS_SECONDS, help="analysis window")
    args = parser.parse_args()
    globals()["ANALYSIS_SECONDS"] = args.seconds
    if (args.out / "packets.jsonl").exists():
        parser.error(f"{args.out} already holds packets; packets are built once")
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    packets = []
    for run_dir in sorted(args.runs.iterdir()):
        if not (run_dir / "run.json").exists() or "." in run_dir.name:
            continue  # unfinished, or a set-aside attempt
        run = load_run(run_dir)
        if not run["rows"]:
            continue
        export = json.loads((args.worlds / f"{run['summary']['premise_id']}.json").read_text(encoding="utf-8"))
        packets += packets_for(run, export)
    rng = random.Random(secrets.randbits(64))
    rng.shuffle(packets)
    with (args.out / "packets.jsonl").open("w", encoding="utf-8") as fh:
        for packet in packets:
            packet["id"] = secrets.token_hex(8)
            packet["images"] = []
            for letter, source in zip("ab", packet.pop("sources")):
                name = f"{packet['id']}_{letter}.jpg"
                save_image(Path(source), args.out / "images" / name)
                packet["images"].append(name)
            fh.write(json.dumps(packet, ensure_ascii=False) + "\n")
    counts = {kind: sum(p["type"] == kind for p in packets) for kind in "CGP"}
    print(f"{len(packets)} packets {counts} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
