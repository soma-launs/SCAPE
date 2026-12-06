#!/usr/bin/env python3
"""Play every fork world under each controller with each of its two tapes.

    python research/branch_study/run_forks.py BASE_URL --token-file FILE --data DIR
        [--arms DEC,OBS] [--seconds 240] [--only f01,f02] [--attempts 6] [--retry-wait 150]

One session per world, controller and tape goes to
DATA/runs/<premise>_<arm>_<L|R>/ (frames, story.jsonl, play.log, run.json),
with the session code of the earlier studies (run_matrix.play). The order of
controllers and tapes rotates with the world index so that neither always
runs first. A finished run is skipped; a session that played less than
--min-seconds is set aside as <run>.attempt<n> and repeated.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "deployed_transition_study"))

import run_matrix  # noqa: E402

LETTER = {"left": "L", "right": "R"}
TURN_SECONDS = 3  # as in tapes.py: turn to face the exit, then walk


async def main(args) -> int:
    run_matrix.PLAY_SECONDS = float(args.seconds)
    run_matrix.CONNECT_ALLOWANCE = args.connect_allowance
    worlds = json.loads((args.data / "worlds.json").read_text(encoding="utf-8"))
    token = args.token_file.expanduser().read_text(encoding="utf-8").strip()
    arms = args.arms.split(",")
    (args.data / "runs").mkdir(parents=True, exist_ok=True)
    for index, premise_id in enumerate(sorted(p for p in worlds if worlds[p].get("usable"))):
        if args.only and premise_id not in args.only.split(","):
            continue
        world = {**worlds[premise_id], "premise_id": premise_id}
        export = json.loads((args.data / "worlds" / f"{premise_id}.json").read_text(encoding="utf-8"))
        sessions = [(arm, side) for arm in arms for side in ("left", "right")]
        turn = index % len(sessions)
        for arm, side in sessions[turn:] + sessions[:turn]:
            run_dir = args.data / "runs" / f"{premise_id}_{arm}_{LETTER[side]}"
            if (run_dir / "run.json").exists():
                if getattr(args, "stop_on_failure", False):
                    prior = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                    if prior["played_seconds"] < args.min_seconds:
                        print(run_dir.name, "has an invalid prior run; inspect before resuming", flush=True)
                        return 1
                print(run_dir.name, "done already")
                continue
            if run_dir.exists():
                run_dir.rename(run_dir.with_name(run_dir.name + f".interrupted{int(time.time())}"))
            yaw = next(edge["yaw"] for edge in world["fork"] if edge["side"] == side)
            route = f"yaw{yaw:g}:{TURN_SECONDS},w:{args.seconds - TURN_SECONDS}"
            run_matrix.ROUTE = route
            started = time.monotonic()
            attempt = 1 + len(list(run_dir.parent.glob(run_dir.name + ".attempt*")))
            first = attempt
            while True:
                summary = await run_matrix.play(args.base, None, token, world, export, arm, run_dir)
                if summary["played_seconds"] >= args.min_seconds or attempt - first + 1 >= args.attempts:
                    break
                shutil.move(str(run_dir), str(run_dir.with_name(run_dir.name + f".attempt{attempt}")))
                print(run_dir.name, f"attempt {attempt} too short", summary["played_seconds"], "- repeating", flush=True)
                attempt += 1
                await asyncio.sleep(args.retry_wait)
            summary.update({"tape": side, "route": route, "attempt": attempt})
            (run_dir / "run.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
            print(run_dir.name, f"{time.monotonic() - started:.0f}s played={summary['played_seconds']}s "
                  f"nodes={summary['nodes_seen']} "
                  f"commits={[(c['target_node_id'], c['applied_before_chunk']) for c in summary['commits']]}",
                  flush=True)
            if getattr(args, "stop_on_failure", False) and summary["played_seconds"] < args.min_seconds:
                print(run_dir.name, "failed all attempts; stopping before the next paid session", flush=True)
                return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--arms", default="DEC,OBS")
    parser.add_argument("--seconds", type=int, default=240)
    parser.add_argument("--min-seconds", type=float, default=235.0)
    parser.add_argument("--only")
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--stop-on-failure", action="store_true",
                        help="stop if a session remains too short; reject invalid saved runs")
    parser.add_argument("--retry-wait", type=float, default=150.0)
    parser.add_argument("--connect-allowance", type=float, default=150.0)
    args = parser.parse_args()
    args.base = args.base.rstrip("/")
    sys.exit(asyncio.run(main(args)))
