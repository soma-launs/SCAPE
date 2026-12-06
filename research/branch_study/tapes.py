#!/usr/bin/env python3
"""Give every fork world its two input tapes: face one exit, then walk.

    python research/branch_study/tapes.py DATA_DIR [--seconds 150]

A scripted player cannot see, so the turn toward the chosen exit is read off
the start scene's key image once, before any session: a model that plays no
other part in the study (Gemini 3.8 Flash) returns the horizontal centre of
each exit landmark as a fraction of the picture width. The yaw that brings
that point to the centre follows from the generator's camera
(focal 503 px at width 832, about 79 degrees across). The tape turns by that
yaw over TURN_SECONDS without walking and then holds the forward key for the
rest of the session: "yaw<deg>:3,w:<rest>". Both tapes of a world are written
to DATA_DIR/worlds.json under "tapes": {"left": ..., "right": ...}.

A world is marked unusable when a landmark is not found in the key image or
the two exits are less than MIN_SEPARATION degrees apart.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "deployed_transition_study"))

import judge  # noqa: E402

MODEL = "google/gemini-3.8-flash"
FOCAL, WIDTH = 503.0, 832.0
TURN_SECONDS = 3
MIN_SEPARATION = 15.0

QUESTION = (
    "This picture is the opening view of a first-person scene. Find {landmark}. "
    "Answer with JSON only: {{\"visible\": true or false, \"x\": the horizontal position of its centre as a "
    "fraction of the picture width, 0 at the left edge and 1 at the right edge}}."
)


def locate(key: str, image_url: str, landmark: str) -> dict:
    body = {"model": MODEL, "temperature": 0, "max_tokens": 800, "reasoning": {"effort": "low"},
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": QUESTION.format(landmark=landmark)},
                {"type": "image_url", "image_url": {"url": image_url}}]}]}
    request = urllib.request.Request(judge.URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        reply = json.loads(response.read())
    return json.loads(reply["choices"][0]["message"]["content"])


def yaw_for(x: float) -> float:
    return math.degrees(math.atan((x - 0.5) * WIDTH / FOCAL))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--seconds", type=int, default=150)
    args = parser.parse_args()
    index = json.loads((args.data / "worlds.json").read_text(encoding="utf-8"))
    key = judge.api_key()
    for premise_id in sorted(index):
        world = index[premise_id]
        if not world.get("usable") or world.get("tapes"):
            continue
        export = json.loads((args.data / "worlds" / f"{premise_id}.json").read_text(encoding="utf-8"))
        image = export["key_images"][export["graph"]["active_scene_id"]]
        tapes, reason = {}, None
        for edge in world["fork"]:
            found = locate(key, image, edge["landmark"])
            edge["key_image_x"] = found.get("x") if found.get("visible") else None
            if edge["key_image_x"] is None:
                reason = f"{edge['landmark']} not found in the key image"
                continue
            edge["yaw"] = round(yaw_for(float(edge["key_image_x"])), 1)
            tapes[edge["side"]] = f"yaw{edge['yaw']:g}:{TURN_SECONDS},w:{args.seconds - TURN_SECONDS}"
        if reason is None:
            yaws = {edge["side"]: edge["yaw"] for edge in world["fork"]}
            if yaws["right"] - yaws["left"] < MIN_SEPARATION:
                reason = f"exits {yaws['right'] - yaws['left']:.0f} degrees apart or on the wrong sides"
        world["tapes"] = tapes if reason is None else None
        if reason is not None:
            world["usable"], world["unusable_reason"] = False, reason
        print(premise_id, "ok" if reason is None else f"UNUSABLE ({reason})",
              {edge["side"]: (edge.get("key_image_x"), edge.get("yaw")) for edge in world["fork"]}, tapes)
    (args.data / "worlds.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
