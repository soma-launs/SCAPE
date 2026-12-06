#!/usr/bin/env python3
"""End-to-end smoke test through a running SCAPE gateway.

Creates a session, waits for `ready`, plays for a few seconds while sending
WASD/mouse input like the browser client, and reports what came back:

    SCAPE_GATEWAY_TOKEN=... python scripts/gateway_smoke.py http://127.0.0.1:8080

It checks the wire contract the app depends on (frame batch keys, story
snapshot) and prints frame throughput. It ends the session unless --keep.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path

import aiohttp

HEARTBEAT = 0.05  # the browser's input heartbeat, seconds
MOUSE_SENS = 0.04  # degrees per pixel, as the browser sends
# World units per latent frame while a movement key is held; the web client sends 0.5.
TSPEED = float(os.environ.get("SCAPE_SMOKE_TSPEED", "0.5"))


async def login_as(http, base: str, email: str, invite_file: Path | None) -> str:
    """Log in as a test account, signing it up with the invite code on first use.

    The password lives only in ~/.scape/e2e-password (created once, 0600).
    """

    secret = Path("~/.scape/e2e-password").expanduser()
    if not secret.exists():
        import secrets as _secrets

        secret.parent.mkdir(parents=True, exist_ok=True)
        secret.write_text(_secrets.token_urlsafe(18), encoding="utf-8")
        secret.chmod(0o600)
    password = secret.read_text(encoding="utf-8").strip()
    async with http.post(f"{base}/api/auth/login", json={"email": email, "password": password}) as resp:
        if resp.status == 200:
            print(f"logged in as {email}")
            return (await resp.json())["token"]
    code = invite_file.expanduser().read_text(encoding="utf-8").strip() if invite_file else None
    async with http.post(f"{base}/api/auth/signup",
                         json={"email": email, "password": password, "invite_code": code}) as resp:
        body = await resp.json()
        if resp.status != 201:
            raise SystemExit(f"signup failed: {resp.status} {body}")
        print(f"signed up {email}")
        return body["token"]


def parse_route(text: str) -> list[tuple[float, list[str], float, float]]:
    """"w:25,w/yaw90:10,yaw-180:12,a:8" -> [(seconds, keys, yaw_deg, pitch_deg)].

    Each segment is KEYS[/yawDEG][/pitchDEG]:SECONDS; the yaw and pitch are
    the totals turned over the segment (positive yaw = mouse right, positive
    pitch = mouse down), spread over the 50 ms heartbeats like a steady hand.
    """

    route = []
    for part in text.split(","):
        spec, seconds = part.strip().rsplit(":", 1)
        keys: list[str] = []
        yaw = pitch = 0.0
        for token in spec.split("/"):
            if token.startswith("yaw"):
                yaw = float(token[3:])
            elif token.startswith("pitch"):
                pitch = float(token[5:])
            elif token:
                keys = list(token)
        route.append((float(seconds), keys, yaw, pitch))
    return route


async def play(http, ws_url: str, play_seconds: float, forward_seconds: float,
               route, frames_out: Path | None, trace_out: Path | None) -> int:
    """Play over one socket and report what came back; 0 when the wire contract held."""
    batches = frames = 0
    first_frame_at = None
    keys_seen: set[str] = set()
    sizes: set[tuple[int, int]] = set()
    story_nodes: set[str] = set()
    control_results: list[str] = []
    other_messages: list[str] = []
    # (arrival_s, chunk_id, chunk_ms, frames, bytes) per batch: separates a
    # slow generator (high chunk_ms) from a slow link (chunk_id gaps).
    trace: list[tuple[float, int, int, int, int]] = []
    connect_at = time.monotonic()
    async with http.ws_connect(ws_url, max_msg_size=64 * 1024 * 1024) as ws:

        async def send_route():
            # Wait for the first frame so the route lines up with what is shown.
            while first_frame_at is None:
                await ws.send_str(json.dumps({"keys": [], "pressed": [], "mdx": 0.0, "mdy": 0.0,
                                              "tspeed": TSPEED, "msens": MOUSE_SENS, "buffered": 0}))
                await asyncio.sleep(HEARTBEAT)
            for seconds, keys, yaw, pitch in route:
                beats = max(1, round(seconds / HEARTBEAT))
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    await ws.send_str(json.dumps({
                        "keys": keys, "pressed": [], "mdx": yaw / MOUSE_SENS / beats,
                        "mdy": pitch / MOUSE_SENS / beats, "tspeed": TSPEED, "msens": MOUSE_SENS,
                        "buffered": 0,
                    }))
                    await asyncio.sleep(HEARTBEAT)

        async def send_input():
            if route:
                return await send_route()
            phase = 0
            while True:
                # Hold W for --forward-seconds counted from the first frame
                # (story setup takes ~20 s after connect), then wander.
                # The server resets its forward counter on any chunk without W.
                walking = first_frame_at is None or time.monotonic() - first_frame_at < forward_seconds
                keys = ["w"] if walking or phase % 40 < 30 else ["a"]
                await ws.send_str(json.dumps({
                    "keys": keys, "pressed": [], "mdx": 3.0 if phase % 20 < 10 else -3.0,
                    "mdy": 0.0, "tspeed": TSPEED, "msens": 0.04, "buffered": 0,
                }))
                phase += 1
                await asyncio.sleep(0.05)  # the browser's 50 ms heartbeat

        sender = asyncio.create_task(send_input())
        try:
            deadline = connect_at + play_seconds
            while time.monotonic() < deadline:
                if route and sender.done():
                    break  # the scripted route is over: nothing after it is part of the run
                try:
                    msg = await ws.receive(timeout=max(0.1, deadline - time.monotonic()))
                except asyncio.TimeoutError:
                    break
                if msg.type != aiohttp.WSMsgType.TEXT:
                    print("websocket closed:", ws.close_code, msg.extra)
                    break
                data = json.loads(msg.data)
                if "frames" not in data:
                    other_messages.append(msg.data[:120])
                    continue
                batches += 1
                frames += len(data["frames"])
                trace.append((round(time.monotonic() - connect_at, 3), int(data.get("chunk_id", -1)),
                              int(data.get("chunk_ms") or 0), len(data["frames"]), len(msg.data),
                              int(data.get("queued_ms") or 0), int(data.get("encode_ms") or 0)))
                keys_seen |= set(data)
                if first_frame_at is None:
                    first_frame_at = time.monotonic()
                if data.get("story"):
                    story_nodes.add(data["story"].get("current_node_id"))
                    result = data["story"].get("last_control_result")
                    if result and (not control_results or control_results[-1] != result.get("request_id")):
                        control_results.append(result.get("request_id"))
                        print(f"  +{time.monotonic() - connect_at:6.1f}s story "
                              f"{result.get('status')} {result.get('code')} "
                              f"{result.get('source_node_id')} -> {result.get('target_node_id')}")
                if frames_out is not None:
                    for i, frame in enumerate(data["frames"]):
                        (frames_out / f"c{int(data['chunk_id']):04d}_{i:02d}.jpg").write_bytes(
                            base64.b64decode(frame))
                    story = data.get("story") or {}
                    with (frames_out / "story.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({
                            "chunk_id": data.get("chunk_id"),
                            "t": round(time.monotonic() - first_frame_at, 2),
                            "chunk_ms": data.get("chunk_ms"),
                            "frames": len(data["frames"]),
                            "node": story.get("current_node_id"),
                            "result": (story.get("last_control_result") or {}).get("request_id"),
                            # The whole result: status, code, edge, and the
                            # chunk it was applied before.
                            "control": story.get("last_control_result"),
                            "lead_in": story.get("lead_in"),
                        }) + "\n")
                jpeg = base64.b64decode(data["frames"][0])
                # JPEG SOF0/SOF2 marker carries height/width.
                for marker in (b"\xff\xc0", b"\xff\xc2"):
                    i = jpeg.find(marker)
                    if i > 0:
                        sizes.add((int.from_bytes(jpeg[i + 7:i + 9], "big"),
                                   int.from_bytes(jpeg[i + 5:i + 7], "big")))
                        break
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    played = time.monotonic() - (first_frame_at or connect_at)
    print(f"batches={batches} frames={frames} "
          f"first_frame_after={((first_frame_at or connect_at) - connect_at):.1f}s "
          f"fps_over_{played:.1f}s={frames / played if played > 0 else 0:.2f}")
    print("batch keys:", sorted(keys_seen))
    print("frame sizes (w,h):", sorted(sizes))
    print("story nodes seen:", sorted(n for n in story_nodes if n))
    print("control results:", control_results[-5:])
    if trace:
        ids = [t[1] for t in trace]
        gaps = sum(1 for a, b in zip(ids, ids[1:]) if b - a > 1)
        skipped = sum(max(0, b - a - 1) for a, b in zip(ids, ids[1:]))
        ms = sorted(t[2] for t in trace)
        kb = sum(t[4] for t in trace) / 1024
        span = trace[-1][0] - trace[0][0] or 1
        print(f"chunks generated {ids[0]}..{ids[-1]} received {len(ids)} skipped {skipped} (gaps {gaps})")
        print(f"chunk_ms median {ms[len(ms) // 2]} p90 {ms[int(len(ms) * 0.9)]} max {ms[-1]}")
        print(f"received {kb:.0f} KiB over {span:.1f}s = {kb / span:.0f} KiB/s; "
              f"batch {kb / len(trace):.0f} KiB avg")
        if trace_out is not None:
            trace_out.write_text(json.dumps({"fields": ["arrival_s", "chunk_id", "chunk_ms", "frames",
                                                        "bytes", "queued_ms", "encode_ms"],
                                             "trace": trace}))
        print("first batches:", trace[:6])
        print("last batches:", trace[-4:])
    if other_messages:
        print("non-frame messages:", other_messages[:3])

    return 0 if frames > 0 and {"frames", "chunk_id", "chunk_ms", "story"} <= keys_seen else 1


async def run(base: str, token: str | None, play_seconds: float, ready_timeout: float, keep: bool,
              world: dict | None = None, forward_seconds: float = 0.0,
              as_user: str | None = None, invite_file: Path | None = None,
              director: str | None = None, trace_out: Path | None = None,
              route: list[tuple[float, list[str], float, float]] | None = None,
              frames_out: Path | None = None, direct_ws: str | None = None,
              world_id: str | None = None) -> int:
    async with aiohttp.ClientSession() as http:
        if direct_ws:
            # A wasd_server speaks the same socket protocol without sessions.
            return await play(http, direct_ws, play_seconds, forward_seconds, route,
                              frames_out, trace_out)
        if as_user:
            token = await login_as(http, base, as_user, invite_file)
        auth = {"Authorization": f"Bearer {token}"}
        t0 = time.monotonic()
        body_json = {"world": world} if world is not None else None
        if as_user and world is not None:
            # Exercise the library: save the world, then play it by id.
            async with http.post(f"{base}/api/worlds", headers=auth, json={"world": world}) as resp:
                saved = await resp.json()
                if resp.status != 201:
                    print("save world failed:", resp.status, saved)
                    return 1
            async with http.get(f"{base}/api/worlds", headers=auth) as resp:
                listed = (await resp.json())["worlds"]
            print(f"saved world {saved['id']} ({saved['title']}); library has {len(listed)}")
            body_json = {"world_id": saved["id"]}
        if world_id is not None:
            # Play a world already in the library; nothing is saved again.
            body_json = {"world_id": world_id}
        if director:
            body_json = {**(body_json or {}), "director": director}
        async with http.post(f"{base}/api/sessions", headers=auth, json=body_json) as resp:
            body = await resp.json()
            if resp.status != 201:
                print("create failed:", resp.status, body)
                return 1
        session_id = body["session_id"]
        print(f"session_id {session_id} director {body.get('director') or 'default'}")
        print(f"session created: {body['state']}")

        last_event = None
        while True:
            async with http.get(f"{base}/api/sessions/{session_id}", headers=auth) as resp:
                body = await resp.json()
            event = body["events"][-1]["event"] if body["events"] else None
            if event != last_event:
                print(f"  +{time.monotonic() - t0:7.1f}s  {body['state']:<12} {event}")
                last_event = event
            if body["state"] in ("ready", "failed", "ended"):
                break
            if time.monotonic() - t0 > ready_timeout:
                print("gave up waiting for ready")
                return 1
            await asyncio.sleep(2)
        if body["state"] != "ready":
            print("session did not become ready:", body.get("error"), body.get("end_reason"))
            return 1
        print(f"ready after {time.monotonic() - t0:.1f}s (gateway ready_seconds={body['ready_seconds']})")

        async with http.post(f"{base}/api/sessions/{session_id}/ticket", headers=auth) as resp:
            ticket = (await resp.json())["ticket"]

        ws_url = base.replace("http", "ws", 1) + f"/api/sessions/{session_id}/ws?ticket={ticket}"
        ok = await play(http, ws_url, play_seconds, forward_seconds, route, frames_out, trace_out)

        async with http.get(f"{base}/api/sessions/{session_id}", headers=auth) as resp:
            print("after disconnect:", (await resp.json())["state"])
        if not keep:
            async with http.delete(f"{base}/api/sessions/{session_id}", headers=auth) as resp:
                print("ended:", (await resp.json())["state"])
        print("SMOKE", "PASS" if ok == 0 else "FAIL")
        return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", help="gateway base URL, e.g. http://127.0.0.1:8080; or a "
                        "wasd_server socket (ws://127.0.0.1:8090/ws) to play it directly")
    parser.add_argument("--play-seconds", type=float, default=20.0)
    parser.add_argument("--ready-timeout", type=float, default=2400.0)
    parser.add_argument("--keep", action="store_true", help="do not end the session")
    parser.add_argument("--trace-out", type=Path, help="write per-batch arrival times (JSON)")
    parser.add_argument("--world", type=Path, help="scape-product world export JSON to play")
    parser.add_argument("--world-id", help="play this saved world by id (with --as-user or a token)")
    parser.add_argument("--forward-seconds", type=float, default=0.0,
                        help="hold W this long after connecting")
    parser.add_argument("--token-file", type=Path, help="read the bearer token from this file")
    parser.add_argument("--as-user", help="log in (or sign up) as this test account email")
    parser.add_argument("--invite-file", type=Path, help="invite code file for --as-user signup")
    parser.add_argument("--route", help='scripted input instead of the default wander, e.g. '
                        '"w:25,w/yaw90:10,yaw-180:12,w/pitch15:5,a:8,s:10" (see parse_route); '
                        "play ends with the route, or at --play-seconds if that comes first")
    parser.add_argument("--frames-out", type=Path,
                        help="save every received JPEG and a story.jsonl per batch here")
    parser.add_argument("--director", help="director model for this session (one of the "
                        "gateway's --director-option values, for A/B runs)")
    args = parser.parse_args()
    token = os.environ.get("SCAPE_GATEWAY_TOKEN")
    if args.token_file:
        token = args.token_file.expanduser().read_text(encoding="utf-8").strip()
    direct_ws = args.base if args.base.startswith(("ws://", "wss://")) else None
    if not token and not args.as_user and not direct_ws:
        print("SCAPE_GATEWAY_TOKEN, --token-file or --as-user is required", file=sys.stderr)
        return 2
    world = json.loads(args.world.read_text(encoding="utf-8")) if args.world else None
    if args.frames_out:
        args.frames_out.mkdir(parents=True, exist_ok=True)
    return asyncio.run(run(args.base.rstrip("/"), token, args.play_seconds, args.ready_timeout,
                           args.keep, world, args.forward_seconds, args.as_user, args.invite_file,
                           args.director, args.trace_out,
                           parse_route(args.route) if args.route else None, args.frames_out,
                           direct_ws, args.world_id))


if __name__ == "__main__":
    sys.exit(main())
