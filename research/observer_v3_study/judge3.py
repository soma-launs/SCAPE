#!/usr/bin/env python3
"""Ask one judge the third study's packets (PROTOCOL.md section 4).

    python research/observer_v3_study/judge3.py MODEL [--data DIR]

C and E packets get the position scale of scape_gateway/landmarks.py for the
edge's exit landmark; P packets get the v1 "does this image show the scene"
question. One line per packet goes to DATA/packets/answers-<model>.jsonl.
The request holds the images and the question only. Answered packets are
skipped, so the command can be resumed; a model answer is never asked again.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "deployed_transition_study"))

import judge  # noqa: E402
from scape_gateway.landmarks import POSITIONS, scale_question  # noqa: E402

shows_prompt = judge.prompt  # the v1 wording, used for P packets


def prompt(packet: dict) -> tuple[str, tuple[str, ...]]:
    if packet["type"] == "P":
        return shows_prompt(packet)
    return scale_question(packet["mark"]["landmark"], packet["mark"]["kind"]), ("position",)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--data", type=Path, default=ROOT / "output" / "observer_v3_study")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    packets_dir = args.data / "packets"
    packets = [json.loads(line) for line in (packets_dir / "packets.jsonl").read_text(encoding="utf-8").splitlines()]
    out = packets_dir / f"answers-{args.model.replace('/', '_')}.jsonl"
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    todo = [packet for packet in packets if packet["id"] not in done]
    random.Random(judge.SEED).shuffle(todo)
    judge.prompt = prompt
    judge.ANSWERS = (*POSITIONS, "yes", "no", "unsure")
    key, fixed = judge.api_key(), judge.sampling(args.model)
    cost = 0.0
    with out.open("a", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        asked = [pool.submit(judge.ask, key, args.model, packet, packets_dir / "images", fixed) for packet in todo]
        for index, future in enumerate(concurrent.futures.as_completed(asked), 1):
            record = future.result()
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            cost += float((record.get("usage") or {}).get("cost") or 0.0)
            if index % 50 == 0 or index == len(todo):
                print(f"{index}/{len(todo)} answered, ${cost:.3f} so far", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
