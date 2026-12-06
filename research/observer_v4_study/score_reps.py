#!/usr/bin/env python3
"""Combine two replicate runs of the replication study (PROTOCOL.md change log).

    python research/observer_v4_study/score_reps.py --arms CLK,OBS,DEC [--rep1 DIR] [--rep2 DIR]

Each replicate must have been judged and scored with score3.py (results.json
holds per-world edge classes). Reports, per arm, the counts of each replicate;
the paired difference between arms of the per-world mean over replicates; and
the agreement between replicates (per-world premature counts, Spearman and
exact-match rates). Writes REP2/results_combined.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "observer_v3_study"))
sys.path.insert(0, str(ROOT / "research" / "deployed_transition_study"))

import score3  # noqa: E402

MEASURES = {
    "premature": lambda es: Fraction(sum(e["class"] == "premature" for e in es), len(es)),
    "grounded": lambda es: Fraction(sum(e["class"] == "grounded" for e in es), len(es)),
    "net": lambda es: Fraction(sum(e["class"] == "grounded" for e in es) - sum(e["class"] == "premature" for e in es), len(es)),
    "committed": lambda es: Fraction(sum("commit_chunk" in e for e in es), len(es)),
}


def spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return out
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return round(cov / (vx * vy), 3) if vx and vy else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="CLK,OBS,DEC")
    parser.add_argument("--rep1", type=Path, default=ROOT / "output" / "observer_v4_study")
    parser.add_argument("--rep2", type=Path, default=ROOT / "output" / "observer_v4_study_rep2")
    args = parser.parse_args()
    arms = args.arms.split(",")
    reps = [json.loads((d / "results.json").read_text(encoding="utf-8"))["majority"]["per_world"] for d in (args.rep1, args.rep2)]
    worlds = sorted(reps[0])
    out: dict = {"arms": arms, "worlds": len(worlds), "by_arm": {}, "paired_mean_over_reps": {}, "replicate_agreement": {}}
    for arm in arms:
        out["by_arm"][arm] = {}
        for r, rep in enumerate(reps, 1):
            flat = [e for pid in worlds for e in rep[pid][arm]]
            counts = Counter(e["class"] for e in flat)
            times = sorted(e["scene_seconds_at_commit"] for e in flat if "commit_chunk" in e)
            out["by_arm"][arm][f"rep{r}"] = {**{c: counts.get(c, 0) for c in score3.CLASSES}, "confirmed": len(times),
                                             "median_scene_s": times[len(times) // 2] if times else None}
        p1 = [sum(e["class"] == "premature" for e in reps[0][pid][arm]) for pid in worlds]
        p2 = [sum(e["class"] == "premature" for e in reps[1][pid][arm]) for pid in worlds]
        out["replicate_agreement"][arm] = {
            "premature_per_world_spearman": spearman(p1, p2),
            "premature_per_world_equal": sum(a == b for a, b in zip(p1, p2)),
            "premature_total_rep1_rep2": [sum(p1), sum(p2)],
        }
    for name, measure in MEASURES.items():
        per_arm = {arm: [(measure(reps[0][pid][arm]) + measure(reps[1][pid][arm])) / 2 for pid in worlds] for arm in arms}
        pairs = [(a, b) for a, b in (("DEC", "CLK"), ("DEC", "OBS"), ("OBS", "CLK")) if a in arms and b in arms]
        out["paired_mean_over_reps"][name] = {f"{a}-{b}": score3.paired(per_arm[a], per_arm[b]) for a, b in pairs}
    (args.rep2 / "results_combined.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for arm in arms:
        print(arm, {r: {k: v for k, v in c.items() if k in ("grounded", "premature", "confirmed", "median_scene_s")}
                    for r, c in out["by_arm"][arm].items()}, out["replicate_agreement"][arm])
    for name, pairs in out["paired_mean_over_reps"].items():
        for pair, st in pairs.items():
            print(f"  {name:9s} {pair}: {st['mean_difference']:+.3f} {st['bootstrap_95']} p={st['sign_flip_p']:.3g} "
                  f"({st['first_higher']}/{st['second_higher']}/{st['tied']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
