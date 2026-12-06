#!/usr/bin/env python3
"""Lint a story-graph JSON for prompt-adherence hazards. Free and offline.

Run before spending a GPU session on a new graph:

    python scripts/lint_story_graph.py examples/scp5000_story_graph.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scape_story import StoryGraph, lint_story_graph  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="story graph JSON file")
    parser.add_argument(
        "--strict", action="store_true", help="exit non-zero on any finding"
    )
    args = parser.parse_args()
    graph = StoryGraph.from_json_file(args.graph)
    findings = lint_story_graph(graph)
    for finding in findings:
        print(finding)
    if not findings:
        print(f"{args.graph}: no findings")
    return 1 if (args.strict and findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
