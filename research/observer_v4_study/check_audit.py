#!/usr/bin/env python3
"""Did every observer-arm session actually run its arrival checks? (PROTOCOL.md change log)

    python research/observer_v4_study/check_audit.py DUMP.json [--data DIR]

DUMP.json is the gateway's qwen_calls rows for the study's sessions. A session
whose arrival checks all failed with an API error is not a session of its arm.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAILED = ("error", "unreadable", "unchecked")


def main(dump: str, data: Path) -> int:
    records = json.loads(Path(dump).read_text(encoding="utf-8"))
    runs = {}
    for path in sorted((data / "runs").glob("*/run.json")):
        if "." in path.parent.name or path.parent.name.endswith("_CLK"):
            continue
        runs[json.loads(path.read_text(encoding="utf-8"))["session_id"]] = path.parent.name
    checks: dict[str, Counter] = defaultdict(Counter)
    latency: dict[str, list[int]] = defaultdict(list)
    for call in records["calls"]:
        run = runs.get(call["session_id"])
        audit = json.loads(call["audit_json"]) if call["audit_json"] else {}
        check = audit.get("arrival_check")
        if run is None or not check:
            continue
        checks[run]["failed" if check.get("position") in FAILED else "ok"] += 1
        if check.get("latency_ms"):
            latency[run.split("_")[1]].append(check["latency_ms"])
    print(len(runs), "observer-arm sessions;", len(checks), "ran arrival checks")
    print("with a failed check:", {run: dict(count) for run, count in sorted(checks.items()) if count["failed"]})
    print("every check failed:", sorted(run for run, count in checks.items() if count["ok"] == 0))
    print("no check at all:", sorted(set(runs.values()) - set(checks)))
    for arm, values in sorted(latency.items()):
        values.sort()
        print(f"{arm}: {len(values)} checks, median {values[len(values) // 2]} ms, p90 {values[int(0.9 * len(values))]} ms")
    return 0


if __name__ == "__main__":
    folder = Path(sys.argv[sys.argv.index("--data") + 1]) if "--data" in sys.argv else ROOT / "output" / "observer_v4_study"
    raise SystemExit(main(sys.argv[1], folder))
