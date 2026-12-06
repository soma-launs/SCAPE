#!/usr/bin/env python3
"""Play every study world under both directors and save what the client saw.

    python research/deployed_transition_study/run_matrix.py BASE_URL --as-user EMAIL
        [--only p01,p02] [--half 0|1]

Order and arms follow PROTOCOL.md sections 2-3: worlds in premise order, the
arm order swapped every two worlds (OBS first on the 1st and 2nd, CLK first on
the 3rd and 4th, ...), one 170 s session per world and arm with the forward key
held. Each run goes to
DATA/runs/<premise id>_<arm>/ (frames, story.jsonl, play.log, run.json). A
finished run is skipped on re-run. A run that never starts or drops before
60 s is repeated once; the first attempt moves to <run>.attempt1.

--half splits the worlds between two processes (0: odd-numbered, 1: even) so
two accounts can use the gateway's two session slots.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gateway_smoke  # noqa: E402

DATA = ROOT / "output" / "deployed_transition_study"
ARMS = {"OBS": None, "CLK": "clock:20:40", "ARR": "arrival",
        "DEC": "arrival:perplexity/pplx-decider-v1.1-27b",
        "D35": "arrival:perplexity/pplx-decider-v1.1-27b@0.35",
        "GFL": "arrival:llm:google/gemini-3.8-flash",
        "HED": "choose:perplexity/pplx-decider-v1.1-27b",
        "LMD": "landmark-director"}
PLAY_SECONDS = 170.0
ROUTE = "w:170"
# The route starts at the first frame, which arrives some seconds after the
# socket opens; the session is held open long enough to cover it.
CONNECT_ALLOWANCE = 45.0  # main() raises it with --connect-allowance
MIN_VALID_SECONDS = 60.0


def summarise(run_dir: Path, arm: str, world: dict, log: str, status: int) -> dict:
    rows = [json.loads(line) for line in (run_dir / "story.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (run_dir / "story.jsonl").exists() else []
    chunks = [row["chunk_id"] for row in rows]
    commits, seen = [], set()
    for row in rows:
        control = row.get("control") or {}
        if control.get("status") == "applied" and control.get("request_id") not in seen:
            seen.add(control["request_id"])
            commits.append({key: control.get(key) for key in (
                "request_id", "code", "edge_id", "source_node_id", "target_node_id",
                "transition_mode", "applied_before_chunk")} | {"seen_at_chunk": row["chunk_id"],
                                                               "seen_at_s": row["t"]})
    session_id = next((line.split()[1] for line in log.splitlines() if line.startswith("session_id ")), None)
    frames = sum(row.get("frames") or 0 for row in rows)
    played = rows[-1]["t"] if rows else 0.0
    return {
        "premise_id": world["premise_id"], "world_id": world["world_id"], "arm": arm,
        "director": ARMS[arm] or "default", "session_id": session_id, "smoke_status": status,
        "batches": len(rows), "frames": frames, "played_seconds": played,
        "first_chunk": chunks[0] if chunks else None, "last_chunk": chunks[-1] if chunks else None,
        "missing_chunks": (chunks[-1] - chunks[0] + 1 - len(set(chunks))) if chunks else None,
        "received_fps": round(frames / played, 2) if played else None,
        "nodes_seen": list(dict.fromkeys(row["node"] for row in rows if row.get("node"))),
        "commits": commits, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


async def play(base: str, email: str | None, token: str | None, world: dict, export: dict | None,
               arm: str, run_dir: Path) -> dict:
    run_dir.mkdir(parents=True)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        try:
            status = await gateway_smoke.run(
                base, token, PLAY_SECONDS + CONNECT_ALLOWANCE, 2400.0, False,
                world=export, as_user=email, director=ARMS[arm],
                route=gateway_smoke.parse_route(ROUTE), frames_out=run_dir,
                world_id=None if export is not None else world["world_id"])
        except Exception as exc:  # noqa: BLE001 - recorded as a failed attempt
            print(f"run raised {type(exc).__name__}: {exc}")
            status = 1
    log = buffer.getvalue()
    (run_dir / "play.log").write_text(log, encoding="utf-8")
    summary = summarise(run_dir, arm, world, log, status)
    (run_dir / "run.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


async def main(args) -> int:
    global DATA, PLAY_SECONDS, ROUTE, CONNECT_ALLOWANCE
    DATA, PLAY_SECONDS, ROUTE = args.data, float(args.seconds), f"w:{args.seconds}"
    CONNECT_ALLOWANCE = args.connect_allowance
    minimum = args.min_seconds if args.min_seconds is not None else MIN_VALID_SECONDS
    arms = args.arms.split(",")
    worlds = json.loads((DATA / "worlds.json").read_text(encoding="utf-8"))
    order = sorted(worlds)
    token = args.token_file.expanduser().read_text(encoding="utf-8").strip() if args.token_file else None
    (DATA / "runs").mkdir(parents=True, exist_ok=True)
    for index, premise_id in enumerate(order):
        if args.only and premise_id not in args.only.split(","):
            continue
        if args.half is not None and index % 2 != args.half:
            continue
        world = worlds[premise_id]
        # A token owner cannot open another account's library entry: it sends the export.
        export = json.loads((DATA / "worlds" / f"{premise_id}.json").read_text(encoding="utf-8")) if token else None
        # The arm order rotates one place every two worlds, so each stream of
        # --half sees every order equally often.
        turn = index // 2 % len(arms)
        for arm in arms[turn:] + arms[:turn]:
            run_dir = DATA / "runs" / f"{premise_id}_{arm}"
            if (run_dir / "run.json").exists():
                if getattr(args, "stop_on_failure", False):
                    prior = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                    if prior["played_seconds"] < minimum:
                        print(run_dir.name, "has an invalid prior run; inspect before resuming", flush=True)
                        return 1
                print(premise_id, arm, "done already")
                continue
            if run_dir.exists():  # an interrupted run: keep it aside, never overwrite
                run_dir.rename(run_dir.with_name(run_dir.name + f".interrupted{int(time.time())}"))
            started = time.monotonic()
            attempt = 1 + len(list(run_dir.parent.glob(run_dir.name + ".attempt*")))
            first = attempt
            while True:
                summary = await play(args.base, None if token else args.as_user, token, world, export, arm, run_dir)
                if summary["played_seconds"] >= minimum or attempt - first + 1 >= args.attempts:
                    break
                shutil.move(str(run_dir), str(run_dir.with_name(run_dir.name + f".attempt{attempt}")))
                print(premise_id, arm, f"attempt {attempt} too short", summary["played_seconds"], "- repeating",
                      flush=True)
                attempt += 1
                await asyncio.sleep(args.retry_wait)
            if attempt > 1:
                summary["attempt"] = attempt
                (run_dir / "run.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
            print(premise_id, arm, f"{time.monotonic() - started:.0f}s",
                  f"played={summary['played_seconds']}s chunks={summary['batches']} "
                  f"missing={summary['missing_chunks']} fps={summary['received_fps']} "
                  f"commits={[(c['request_id'][:6], c['applied_before_chunk']) for c in summary['commits']]}",
                  flush=True)
            if getattr(args, "stop_on_failure", False) and summary["played_seconds"] < minimum:
                print(run_dir.name, "failed all attempts; stopping before the next paid session", flush=True)
                return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("--as-user")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--only")
    parser.add_argument("--half", type=int, choices=(0, 1))
    parser.add_argument("--data", type=Path, default=DATA, help="study directory (worlds.json, worlds/, runs/)")
    parser.add_argument("--arms", default="OBS,CLK")
    parser.add_argument("--seconds", type=int, default=170, help="length of the forward-key tape")
    parser.add_argument("--min-seconds", type=float, help="a shorter session is repeated (default 60)")
    parser.add_argument("--attempts", type=int, default=2, help="tries per session in this invocation")
    parser.add_argument("--stop-on-failure", action="store_true",
                        help="stop if a session remains too short; reject invalid saved runs")
    parser.add_argument("--retry-wait", type=float, default=0.0, help="seconds to wait before a repeat")
    parser.add_argument("--connect-allowance", type=float, default=CONNECT_ALLOWANCE,
                        help="seconds the session may wait for its first frame without shortening the tape")
    args = parser.parse_args()
    if bool(args.as_user) == bool(args.token_file):
        parser.error("give exactly one of --as-user and --token-file")
    args.base = args.base.rstrip("/")
    sys.exit(asyncio.run(main(args)))
