"""Prepare an example world and serve its director on the GPU host's loopback."""
import argparse
import asyncio
import hmac
import io
import json
import os
from pathlib import Path
import tarfile

from aiohttp import web

from scape_gateway.qwen import QwenRelay, director_factory
from scape_gateway.worlds import build_bundle


async def local_images_only(_url: str) -> bytes:
    raise ValueError("Demo worlds must embed all key images")


def director_app(relay, hints, token: str) -> web.Application:
    lock = asyncio.Lock()

    async def propose(request: web.Request) -> web.Response:
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), token.encode()):
            raise web.HTTPUnauthorized()
        try:
            raw = await request.json()
            if not isinstance(raw, dict):
                raise ValueError("expected a JSON object")
            # shortcut: one play per relay process, restart it for a fresh session.
            async with lock:
                reply = await relay.propose("demo", raw, hints=hints)
            return web.json_response(reply)
        except (KeyError, TypeError, ValueError):
            return web.json_response({"error": "invalid director request"}, status=400)
        except OverflowError:
            return web.json_response({"error": "director call limit reached"}, status=429)

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_post("/propose", propose)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--director", default="arrival:perplexity/pplx-decider-v1.1-27b")
    args = parser.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY")
    token = os.environ.get("LINGBOT_QWEN_PROXY_TOKEN")
    if not args.prepare_only:
        if not token:
            parser.error("set LINGBOT_QWEN_PROXY_TOKEN")
        if args.director.startswith(("arrival:", "choose:", "openrouter:")) and not key:
            parser.error("set OPENROUTER_API_KEY for this director")

    world = json.loads(args.world.read_text(encoding="utf-8"))
    bundle = asyncio.run(build_bundle(world, local_images_only))
    args.output.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(bundle.data), mode="r:gz") as archive:
        archive.extractall(args.output, filter="data")
    print(f"{bundle.title}: {bundle.scene_count} scenes, {bundle.edge_count} edges → {args.output}", flush=True)
    if not args.prepare_only:
        relay = QwenRelay(director_factory(args.director, openrouter_key=key))
        web.run_app(director_app(relay, bundle.hints, f"Bearer {token}"), host="127.0.0.1", port=18091)


if __name__ == "__main__":
    main()
