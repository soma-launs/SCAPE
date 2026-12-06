#!/usr/bin/env python3
"""Sweep synthetic director latency without loading a model or using a GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scape_story.director_replay import ReplaySettings, replay_story_director


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[1, 3])
    parser.add_argument("--latency-seconds", nargs="+", type=float, default=[0, 3.6, 8])
    parser.add_argument("--generation-fps", type=float, default=5.0,
                        help="constant simulated generated frames per wall second")
    parser.add_argument("--generation-chunk-ms", type=float,
                        help="override FPS clock with constant milliseconds per chunk")
    parser.add_argument("--playback-fps", type=float, default=16.0)
    parser.add_argument("--duration-seconds", type=float, default=15.0,
                        help="playback horizon; ends after the enclosing whole chunk")
    parser.add_argument("--video-frames", type=int,
                        help="exact whole-chunk frame budget, overriding duration (e.g. 237 for chunk sizes 1 and 3)")
    parser.add_argument("--min-call-interval-seconds", type=float, default=2.0)
    parser.add_argument("--max-proposal-age-chunks", type=int, default=8)
    parser.add_argument("--input-mode", choices=["continuous", "idle"], default="continuous")
    parser.add_argument("--idle-advance-seconds", type=float, default=5.0)
    parser.add_argument("--linear-advance-seconds", type=float, default=12.0)
    parser.add_argument("--minimum-scene-seconds", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        fixture_bytes = args.fixture.read_bytes()
        fixture = json.loads(fixture_bytes)
        runs = [
            replay_story_director(fixture, ReplaySettings(
                chunk_size=chunk_size, latency_seconds=latency,
                generation_fps=args.generation_fps,
                generation_chunk_ms=args.generation_chunk_ms,
                playback_fps=args.playback_fps, duration_seconds=args.duration_seconds,
                video_frames=args.video_frames,
                min_call_interval_seconds=args.min_call_interval_seconds,
                max_proposal_age_chunks=args.max_proposal_age_chunks,
                input_mode=args.input_mode,
                idle_advance_seconds=args.idle_advance_seconds,
                linear_advance_seconds=args.linear_advance_seconds,
                minimum_scene_seconds=args.minimum_scene_seconds,
            ))
            for chunk_size in args.chunk_sizes for latency in args.latency_seconds
        ]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    report = {
        "schema_version": 1, "provenance": "synthetic",
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "clock": "constant_chunk_ms" if args.generation_chunk_ms is not None else "constant_generated_fps",
        "target_visual_success": "not_measured",
        "runs": runs,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"wrote {len(runs)} synthetic runs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
