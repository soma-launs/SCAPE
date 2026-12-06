#!/usr/bin/env python3
"""Ask an independent model the packets' questions (PROTOCOL.md section 5).

    python research/deployed_transition_study/judge.py MODEL [--packets DIR] [--types C,G,P]

Sends each packet's images and question to MODEL through OpenRouter (temperature
0 and a fixed seed where the model accepts them) and appends one line per packet to
PACKETS/answers-<model slug>.jsonl. The request holds only the images and the
question text below: no arm, run, chunk or controller state. Packets already
answered are skipped, so the command can be resumed. A model reply that is not
the expected JSON is stored as "invalid" and never asked again; only a
transport failure with no model output is re-sent, at most twice.

The API key is read from SSM (/scape-gateway/openrouter-api-key) through the
AWS CLI and is neither printed nor written anywhere.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output" / "deployed_transition_study"
URL = "https://openrouter.ai/api/v1/chat/completions"
ANSWERS = ("yes", "no", "unsure")
SEED = 20261006

SYSTEM = ("You judge still frames taken from an interactive first-person video. "
          "Answer only from what is visible in the images. Reply with one JSON object and nothing else.")
GOAL = ("Image A is where this scene started. Image B is a later moment in the same scene, "
        "seen through the player's eyes.\n"
        "The scene's goal for the player is: \"{condition}\"\n"
        "Question \"goal\": at the moment of image B, has the player accomplished this goal?\n"
        "- If the goal is to reach, enter or pass through a place or object, answer yes when the player "
        "has arrived at it: in image B it is directly in front of the player at close range, or the player "
        "is passing or past it. Answer no when it is still at a distance or not visible.\n"
        "- If the goal is for something to appear or happen, answer yes when that is visible in image B.\n"
        "Answer yes, no or unsure.\n")
COHERENT = ("Question \"coherent\": is {which} a coherent view of a recognizable place, as opposed to a "
            "collapsed, smeared or abstract picture? Answer yes, no or unsure.\n")
SHOWS = ("Does this image show the following scene?\n\"{scene}\"\n"
         "Question \"shows\": answer yes if the scene's main elements are present, no if the image "
         "shows a different place or a collapsed picture, or unsure.\n")


def prompt(packet: dict) -> tuple[str, tuple[str, ...]]:
    """The question text and the answer fields it expects."""
    kind, question = packet["type"], packet["question"]
    if kind == "P":
        return SHOWS.format(scene=question["scene"]) + \
            'Reply as {"shows": "...", "reason": "<one sentence>"}', ("shows",)
    if kind == "C":
        return GOAL.format(condition=question["condition"]) + \
            'Reply as {"goal": "...", "reason": "<one sentence>"}', ("goal",)
    if question.get("condition"):
        return GOAL.format(condition=question["condition"]) + COHERENT.format(which="image B") + \
            'Reply as {"goal": "...", "coherent": "...", "reason": "<one sentence>"}', ("goal", "coherent")
    return ("Image A is where this scene started. Image B is a later moment in the same scene.\n"
            + COHERENT.format(which="image B")
            + 'Reply as {"coherent": "...", "reason": "<one sentence>"}'), ("coherent",)


def api_key() -> str:
    result = subprocess.run(
        ["aws", "ssm", "get-parameter", "--profile", "launs", "--region", "ap-northeast-2",
         "--name", "/scape-gateway/openrouter-api-key", "--with-decryption",
         "--query", "Parameter.Value", "--output", "text"],
        capture_output=True, text=True, check=True)
    return result.stdout.strip()


def sampling(model: str) -> dict:
    """Temperature 0 and a fixed seed, for the parameters this model accepts."""
    with urllib.request.urlopen(URL.replace("chat/completions", "models"), timeout=60) as response:
        listing = json.loads(response.read())["data"]
    accepted = next(entry for entry in listing if entry["id"] == model).get("supported_parameters") or []
    return {name: value for name, value in (("temperature", 0), ("seed", SEED)) if name in accepted}


def ask(key: str, model: str, packet: dict, image_dir: Path, fixed: dict) -> dict:
    text, fields = prompt(packet)
    content = [{"type": "text", "text": text}]
    for letter, name in zip("AB", packet["images"]):
        if len(packet["images"]) > 1:
            content.append({"type": "text", "text": f"Image {letter}:"})
        data = base64.b64encode((image_dir / name).read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
    body = json.dumps({
        "model": model, **fixed, "max_tokens": 1500,
        "reasoning": {"effort": "low"}, "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
    }).encode()
    request = urllib.request.Request(URL, data=body, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    record = {"id": packet["id"], "type": packet["type"], "model_requested": model, "sampling": fixed}
    started = time.monotonic()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                reply = json.loads(response.read())
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            # No model output reached us: re-sending is not a second judgment.
            record["transport_errors"] = record.get("transport_errors", 0) + 1
            record["last_transport_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            time.sleep(5 * (attempt + 1))
    else:
        return {**record, "status": "invalid", "why": "no response after three sends"}
    record["latency_s"] = round(time.monotonic() - started, 2)
    record["model_returned"] = reply.get("model")
    record["provider"] = reply.get("provider")
    record["usage"] = reply.get("usage")
    try:
        raw = reply["choices"][0]["message"]["content"]
        answer = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        values = {field: str(answer[field]).strip().lower() for field in fields}
        if any(value not in ANSWERS for value in values.values()):
            raise ValueError(f"answer outside {ANSWERS}: {values}")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return {**record, "status": "invalid", "why": f"{type(exc).__name__}: {str(exc)[:160]}",
                "raw": json.dumps(reply)[:1500]}
    return {**record, "status": "ok", **values, "reason": str(answer.get("reason", ""))[:400]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--packets", type=Path, default=DATA / "packets")
    parser.add_argument("--types", default="C,G,P")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8, help="requests in flight; each packet is still asked once")
    args = parser.parse_args()
    wanted = set(args.types.split(","))
    packets = [json.loads(line) for line in (args.packets / "packets.jsonl").read_text(encoding="utf-8").splitlines()]
    packets = [packet for packet in packets if packet["type"] in wanted]
    out = args.packets / f"answers-{args.model.replace('/', '_')}.jsonl"
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    todo = [packet for packet in packets if packet["id"] not in done]
    random.Random(SEED).shuffle(todo)
    if args.limit:
        todo = todo[:args.limit]
    key, fixed = api_key(), sampling(args.model)
    cost = 0.0
    with out.open("a", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        asked = [pool.submit(ask, key, args.model, packet, args.packets / "images", fixed) for packet in todo]
        for index, future in enumerate(concurrent.futures.as_completed(asked), 1):
            record = future.result()
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            cost += float((record.get("usage") or {}).get("cost") or 0.0)
            if index % 25 == 0 or index == len(todo):
                print(f"{index}/{len(todo)} answered, ${cost:.3f} so far", flush=True)
    print(f"{len(done)} answered before, {len(todo)} now -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
