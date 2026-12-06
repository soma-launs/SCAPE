"""aiohttp application: auth, session API and the transparent WebSocket proxy.

Routes (all JSON unless noted):

    GET    /healthz
    POST   /api/sessions                    start a session (provisions a GPU)
    GET    /api/sessions/{id}               state + progress events
    DELETE /api/sessions/{id}               end the session, release the GPU
    POST   /api/sessions/{id}/ticket        one-time WebSocket ticket
    GET    /api/sessions/{id}/story         pass-through of the pod's story state
    GET    /api/sessions/{id}/ws?ticket=…   WebSocket, proxied verbatim to the pod
    GET    /api/sessions                    the caller's recent sessions
    GET    /play                            browser test client

Accounts and saved worlds (see accounts.py):

    GET    /api/auth/config                 {signup_mode}
    POST   /api/auth/signup                 {email, password, invite_code?} -> {user, token}
    POST   /api/auth/login                  {email, password} -> {user, token}
    POST   /api/auth/logout
    GET    /api/me
    GET    /api/worlds                      the caller's saved worlds
    POST   /api/worlds                      {world, title?} save a scape-product export
    GET    /api/worlds/{id}                 {..., world}
    PUT    /api/worlds/{id}                 {world, title?}
    DELETE /api/worlds/{id}
    POST   /api/sessions                    {world_id} plays a saved world

Pod-only (authenticated with the per-session pod token):

    GET    /internal/pods/bundle            this session's world bundle (tar.gz)
    POST   /internal/qwen/propose           Bedrock Qwen director call

Browsers cannot set headers on a WebSocket, so `/ws` authenticates with a
short-lived single-use ticket obtained through the bearer-authenticated API.

The proxy never buffers, merges or rewrites messages. `chunk_id`, `story` and
the frame batch must stay one unit for stale-proposal checks, and reading the
next upstream message only after the browser write completes keeps the
server's own bounded send queue in charge of backpressure.
"""

from __future__ import annotations

import asyncio
import collections
import hmac
import json
import logging
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import aiohttp
from aiohttp import WSMsgType, web

from .accounts import AccountError, Accounts
from .authoring import AuthoringService
from .music import OpenRouterMusic, decode_mp3
from .qwen import QwenRelay
from .sessions import GatewayError, SessionManager, SessionNotFound
from .lead_ins import LeadInService
from .worlds import (
    DEFAULT_NAVIGATION_FALLBACK_CHUNKS,
    MAX_IMAGE_BYTES,
    WorldError,
    build_bundle,
    convert_export,
)

log = logging.getLogger("scape_gateway.app")

STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass(frozen=True)
class GatewayConfig:
    navigation_fallback_chunks: int = DEFAULT_NAVIGATION_FALLBACK_CHUNKS
    # Empty means any https host. In deployment, pin the product's image host
    # (e.g. the Supabase storage domain) so the gateway cannot be used to fetch
    # arbitrary URLs.
    image_hosts: frozenset[str] = field(default_factory=frozenset)
    max_request_bytes: int = 48 * 1024 * 1024
    # Optional scape-product-shaped export offered to the /play test page.
    sample_world: Path | None = None


MANAGER_KEY = web.AppKey("manager", SessionManager)
HTTP_KEY = web.AppKey("http", aiohttp.ClientSession)
TOKENS_KEY = web.AppKey("tokens", dict)
CONFIG_KEY = web.AppKey("config", GatewayConfig)
QWEN_KEY = web.AppKey("qwen", object)
ACCOUNTS_KEY = web.AppKey("accounts", object)
LEAD_INS_KEY = web.AppKey("lead_ins", object)
BACKGROUND_KEY = web.AppKey("background", object)
LOGIN_FAILS_KEY = web.AppKey("login_fails", dict)
AUTHORING_KEY = web.AppKey("authoring", object)
MUSIC_KEY = web.AppKey("music", object)
MUSIC_BUSY_KEY = web.AppKey("music_busy", set)

LOGIN_FAIL_LIMIT = 10          # failed logins per client address ...
LOGIN_FAIL_WINDOW = 300.0      # ... within this many seconds

# Application close codes (4000-4999) the app can show without parsing text.
# The close reason carries the same stable code string.
CLOSE_SESSION_NOT_READY = 4409   # session_not_ready: not warmed yet, or a player is connected
CLOSE_SESSION_ENDED = 4410       # session_ended: ended/failed/idle/max duration while playing
CLOSE_UPSTREAM_BUSY = 4429       # upstream_busy: the pod answered 409 already playing
CLOSE_UPSTREAM_UNREACHABLE = 4502  # upstream_unreachable: pod did not accept the WebSocket

UPSTREAM_MAX_MSG = 64 * 1024 * 1024

# A freshly started pod can answer HTTP through the RunPod proxy while a
# WebSocket upgrade still gets an empty 404 for a while (seen 2026-09-23: the
# server never saw the request; the proxy gave up after 30 s). Keep retrying
# those transient answers instead of failing the player's first connection.
UPSTREAM_RETRY_STATUSES = frozenset({404, 502, 503, 504})
UPSTREAM_CONNECT_DEADLINE = 90.0
UPSTREAM_RETRY_DELAY = 2.0
# The proxy held the first attempt for 30 s before its 404; cap each attempt
# so a route that appears meanwhile is picked up within seconds.
UPSTREAM_ATTEMPT_TIMEOUT = 10.0


def parse_tokens(raw: str) -> dict[str, str]:
    """`name:token,name2:token2` -> {token: name}."""

    tokens: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in raw.split(","))):
        name, sep, token = item.partition(":")
        if not sep or not name or len(token) < 16:
            raise ValueError("SCAPE_GATEWAY_TOKENS entries must be name:token (token >= 16 chars)")
        tokens[token] = name
    return tokens


def _error(exc: GatewayError) -> web.Response:
    return web.json_response(
        {"error": {"code": exc.code, "message": str(exc)}}, status=exc.status
    )


def _bearer(request: web.Request) -> str:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def _owner(request: web.Request) -> str:
    """Service token name, or `user:<id>` for a logged-in account."""

    token = _bearer(request)
    if token:
        for known, name in request.app[TOKENS_KEY].items():
            if hmac.compare_digest(known, token):
                return name
        accounts: Accounts | None = request.app[ACCOUNTS_KEY]
        if accounts is not None:
            user = accounts.user_for_token(token)
            if user is not None:
                return user.owner
    raise web.HTTPUnauthorized(
        text='{"error":{"code":"unauthorized","message":"bearer token required"}}',
        content_type="application/json",
    )


async def healthz(request: web.Request) -> web.Response:
    manager = request.app[MANAGER_KEY]
    return web.json_response({"ok": True, "active_sessions": len(manager.active())})


def _problem(status: int, code: str, message: str) -> web.Response:
    return web.json_response({"error": {"code": code, "message": message}}, status=status)


async def _fetch_image(app: web.Application, url: str) -> bytes:
    config = app[CONFIG_KEY]
    host = (urlsplit(url).hostname or "").lower()
    if config.image_hosts and host not in config.image_hosts:
        raise WorldError(f"key image host {host} is not allowed")
    try:
        async with app[HTTP_KEY].get(url, timeout=aiohttp.ClientTimeout(total=20)) as response:
            if response.url.scheme != "https":
                raise WorldError("key image redirected away from https")
            if response.status != 200:
                raise WorldError(f"key image download failed with HTTP {response.status}")
            data = bytearray()
            async for chunk in response.content.iter_chunked(1 << 16):
                data += chunk
                if len(data) > MAX_IMAGE_BYTES:
                    raise WorldError("key image is too large")
            return bytes(data)
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        raise WorldError(f"key image download failed: {type(exc).__name__}") from exc


async def create_session(request: web.Request) -> web.Response:
    owner = _owner(request)
    manager = request.app[MANAGER_KEY]
    world = None
    director = None
    world_id = None
    if request.can_read_body:
        try:
            body = await request.json()
        except ValueError:
            return _problem(400, "bad_request", "body must be JSON")
        if not isinstance(body, dict):
            return _problem(400, "bad_request", "body must be a JSON object")
        export = body.get("world")
        director = body.get("director")
        if director is not None:
            relay: QwenRelay | None = request.app[QWEN_KEY]
            if relay is None or not isinstance(director, str) or not relay.accepts(director):
                return _problem(400, "bad_request", "unknown director")
        if body.get("world_id") is not None:
            accounts: Accounts | None = request.app[ACCOUNTS_KEY]
            if accounts is None:
                return _problem(400, "bad_request", "this gateway has no world library")
            try:
                saved = await asyncio.to_thread(accounts.load_world, owner, str(body["world_id"]))
            except AccountError as exc:
                return _problem(exc.status, exc.code, str(exc))
            export = saved["world"]
            world_id = saved["id"]
        if export is not None:
            try:
                # Cached per world; a first-seen world waits for one Qwen call.
                cues = await request.app[LEAD_INS_KEY].cues_for(export)
                world = await build_bundle(
                    export,
                    lambda url: _fetch_image(request.app, url),
                    navigation_fallback_chunks=request.app[CONFIG_KEY].navigation_fallback_chunks,
                    cues=cues,
                )
            except WorldError as exc:
                return _problem(422, "invalid_world", str(exc))
    try:
        session = await manager.create(owner, world=world, director=director, world_id=world_id)
    except GatewayError as exc:
        return _error(exc)
    return web.json_response(session.to_public(manager.clock()), status=201)


async def list_sessions(request: web.Request) -> web.Response:
    owner = _owner(request)
    manager = request.app[MANAGER_KEY]
    if manager.store is None:
        rows = [s.to_public(manager.clock()) for s in manager.active() if s.owner == owner]
        return web.json_response({"sessions": rows})
    rows = await asyncio.to_thread(manager.store.list_for_owner, owner, 50)
    keep = ("id", "state", "created_at", "updated_at", "world_title", "story_id",
            "scene_count", "error_code", "end_reason", "ready_seconds")
    return web.json_response({"sessions": [
        {("session_id" if k == "id" else k): row[k] for k in keep} for row in rows
    ]})


# -- accounts and saved worlds ----------------------------------------------------

def _accounts(request: web.Request) -> Accounts:
    accounts = request.app[ACCOUNTS_KEY]
    if accounts is None:
        raise web.HTTPNotFound(text="accounts are not enabled on this gateway")
    return accounts


async def _json_object(request: web.Request) -> dict:
    try:
        body = await request.json()
    except ValueError:
        raise web.HTTPBadRequest(text="body must be JSON")
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    return body


def _account_error(exc: AccountError) -> web.Response:
    return _problem(exc.status, exc.code, str(exc))


async def auth_config(request: web.Request) -> web.Response:
    accounts = request.app[ACCOUNTS_KEY]
    return web.json_response({"signup_mode": accounts.signup_mode if accounts else "disabled"})


async def signup(request: web.Request) -> web.Response:
    accounts = _accounts(request)
    body = await _json_object(request)
    try:
        user = await asyncio.to_thread(
            accounts.signup, body.get("email", ""), body.get("password", ""), body.get("invite_code"))
        token = await asyncio.to_thread(accounts.issue_token, user)
    except AccountError as exc:
        return _account_error(exc)
    return web.json_response({"user": user.to_public(), "token": token}, status=201)


async def login(request: web.Request) -> web.Response:
    accounts = _accounts(request)
    client = request.headers.get("X-Forwarded-For", request.remote or "?").split(",")[0].strip()
    fails: collections.deque = request.app[LOGIN_FAILS_KEY].setdefault(client, collections.deque())
    now = time.monotonic()
    while fails and now - fails[0] > LOGIN_FAIL_WINDOW:
        fails.popleft()
    if len(fails) >= LOGIN_FAIL_LIMIT:
        return _problem(429, "too_many_attempts", "too many failed logins; try again in a few minutes")
    body = await _json_object(request)
    try:
        user, token = await asyncio.to_thread(
            accounts.login, body.get("email", ""), body.get("password", ""))
    except AccountError as exc:
        fails.append(now)
        return _account_error(exc)
    fails.clear()
    return web.json_response({"user": user.to_public(), "token": token})


async def logout(request: web.Request) -> web.Response:
    accounts = _accounts(request)
    token = _bearer(request)
    if token:
        await asyncio.to_thread(accounts.logout, token)
    return web.Response(status=204)


async def me(request: web.Request) -> web.Response:
    owner = _owner(request)
    accounts = request.app[ACCOUNTS_KEY]
    if owner.startswith("user:") and accounts is not None:
        user = accounts.user_for_token(_bearer(request))
        return web.json_response({"kind": "user", "user": user.to_public() if user else None})
    return web.json_response({"kind": "service", "name": owner})


def _world_fields(body: dict) -> tuple[dict, str, int]:
    export = body.get("world")
    try:
        graph, _ = convert_export(export)  # structural check; images are fetched at play time
    except WorldError as exc:
        raise AccountError("invalid_world", str(exc), 422)
    title = body.get("title") or (export.get("graph") or {}).get("title") or "Untitled world"
    if not isinstance(title, str):
        raise AccountError("invalid_world", "title must be a string", 422)
    return export, title.strip()[:120] or "Untitled world", len(graph["nodes"])


async def list_worlds(request: web.Request) -> web.Response:
    owner = _owner(request)
    rows = await asyncio.to_thread(_accounts(request).list_worlds, owner)
    return web.json_response({"worlds": rows})


async def create_world(request: web.Request) -> web.Response:
    owner = _owner(request)
    accounts = _accounts(request)
    body = await _json_object(request)
    try:
        export, title, scenes = _world_fields(body)
        saved = await asyncio.to_thread(
            accounts.save_world, owner, export, title=title, scene_count=scenes)
    except AccountError as exc:
        return _account_error(exc)
    _in_background(request.app, request.app[LEAD_INS_KEY].warm(export))
    return web.json_response(saved, status=201)


async def get_world(request: web.Request) -> web.Response:
    owner = _owner(request)
    try:
        world = await asyncio.to_thread(
            _accounts(request).load_world, owner, request.match_info["world_id"])
    except AccountError as exc:
        return _account_error(exc)
    return web.json_response(world)


async def update_world(request: web.Request) -> web.Response:
    owner = _owner(request)
    accounts = _accounts(request)
    body = await _json_object(request)
    try:
        export, title, scenes = _world_fields(body)
        saved = await asyncio.to_thread(
            accounts.save_world, owner, export, title=title, scene_count=scenes,
            world_id=request.match_info["world_id"])
    except AccountError as exc:
        return _account_error(exc)
    _in_background(request.app, request.app[LEAD_INS_KEY].warm(export))
    return web.json_response(saved)


async def delete_world(request: web.Request) -> web.Response:
    owner = _owner(request)
    try:
        await asyncio.to_thread(_accounts(request).delete_world, owner, request.match_info["world_id"])
    except AccountError as exc:
        return _account_error(exc)
    return web.Response(status=204)


async def world_music(request: web.Request) -> web.Response:
    owner = _owner(request)
    accounts = _accounts(request)
    world_id = request.match_info["world_id"]
    scene_id = request.match_info.get("scene_id")
    try:
        if scene_id is None:
            return web.json_response({"tracks": await asyncio.to_thread(accounts.list_music, owner, world_id)})
        if request.method == "GET":
            data = await asyncio.to_thread(accounts.get_music, owner, world_id, scene_id)
            return web.Response(body=data, content_type="audio/mpeg", headers={"Cache-Control": "private, no-store"})
        if request.method == "DELETE":
            await asyncio.to_thread(accounts.delete_music, owner, world_id, scene_id)
            return web.Response(status=204)
        body = await _json_object(request)
        if request.method == "PUT":
            try:
                data = decode_mp3(body.get("audio"))
            except ValueError as exc:
                raise AccountError("invalid_music", str(exc), 422) from exc
            track = await asyncio.to_thread(accounts.save_music, owner, world_id, scene_id,
                                             data, source="upload")
            return web.json_response(track)
        music: OpenRouterMusic | None = request.app[MUSIC_KEY]
        if music is None:
            raise AccountError("music_unavailable", "Music generation is unavailable. Upload an MP3 instead.", 503)
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 2000:
            raise AccountError("invalid_music", "Describe the music in 2,000 characters or fewer.", 422)
        world = await asyncio.to_thread(accounts.load_world, owner, world_id)
        if scene_id not in world["world"]["graph"]["scenes"]:
            raise AccountError("scene_not_found", "scene not found", 404)
        busy: set[str] = request.app[MUSIC_BUSY_KEY]
        if owner in busy:
            raise AccountError("music_busy", "Music is already being generated. Wait for it to finish.", 409)
        busy.add(owner)
        try:
            data = await asyncio.to_thread(music.generate, prompt.strip())
        finally:
            busy.discard(owner)
        track = await asyncio.to_thread(accounts.save_music, owner, world_id, scene_id,
                                         data, source="generated", prompt=prompt.strip())
        return web.json_response(track)
    except AccountError as exc:
        return _account_error(exc)
    except RuntimeError as exc:
        return _problem(502, "music_generation_failed", str(exc))


async def creation_config(request: web.Request) -> web.Response:
    _owner(request)
    return web.json_response({"enabled": request.app[AUTHORING_KEY] is not None,
                              "max_story_characters": 20000})


async def creation_jobs(request: web.Request) -> web.Response:
    owner = _owner(request)
    service: AuthoringService | None = request.app[AUTHORING_KEY]
    if service is None:
        return _problem(503, "creation_unavailable", "World creation is unavailable. Please try again later.")
    try:
        job_id = request.match_info.get("job_id")
        if request.method == "GET":
            result = service.get(owner, job_id) if job_id else {"jobs": service.list(owner)}
        elif job_id:
            result = service.retry(owner, job_id)
        else:
            result = service.start(owner, await _json_object(request))
        return web.json_response(result, status=202 if request.method == "POST" else 200)
    except AccountError as exc:
        return _account_error(exc)


def _pod_session(request: web.Request):
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise web.HTTPUnauthorized(text="pod token required")
    try:
        return request.app[MANAGER_KEY].session_for_pod_token(token)
    except SessionNotFound:
        raise web.HTTPUnauthorized(text="unknown or finished session")


async def pod_bundle(request: web.Request) -> web.StreamResponse:
    manager = request.app[MANAGER_KEY]
    session = _pod_session(request)
    if session.bundle_key is None or manager.bundles is None:
        raise web.HTTPNotFound(text="this session has no world bundle")
    data = await manager.bundles.get(session.bundle_key)
    manager._event(session, "bundle_downloaded", {"bytes": len(data)})
    return web.Response(body=data, content_type="application/gzip",
                        headers={"X-Bundle-Sha256": session.bundle_sha256 or ""})


async def qwen_propose(request: web.Request) -> web.Response:
    session = _pod_session(request)
    relay: QwenRelay | None = request.app[QWEN_KEY]
    if relay is None:
        return web.json_response({"error": "this gateway has no Qwen director"}, status=503)
    manager = request.app[MANAGER_KEY]
    try:
        raw = await request.json()
        result = await relay.propose(
            session.id, raw, director=session.director,
            hints=session.hints)
    except OverflowError as exc:
        return web.json_response({"error": str(exc)}, status=429)
    except (ValueError, KeyError, TypeError) as exc:
        return web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=400)
    except Exception as exc:  # noqa: BLE001 - reported to the pod like the local proxy did
        log.warning("qwen call for %s failed: %s", session.id, exc)
        if manager.store is not None:
            await asyncio.to_thread(
                manager.store.record_qwen_call, session.id, latency_ms=None, decision=None,
                edge_id=None, confidence=None, error=f"{type(exc).__name__}: {exc}"[:500], audit=None,
            )
        return web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=502)
    call = result["call"]
    if manager.store is not None:
        await asyncio.to_thread(
            manager.store.record_qwen_call, session.id, latency_ms=call.get("latency_ms"),
            decision=call.get("decision"), edge_id=call.get("edge_id"),
            confidence=call.get("confidence"), error=None, audit=result.get("audit"),
        )
    return web.json_response(result)


async def play_page(request: web.Request) -> web.StreamResponse:
    return web.FileResponse(STATIC_DIR / "play.html", headers={"Cache-Control": "no-store"})


def _in_background(app: web.Application, coro) -> None:
    """Run best-effort work (lead-in authoring) without blocking the response."""
    tasks: set = app[BACKGROUND_KEY]
    task = asyncio.create_task(coro)
    tasks.add(task)
    task.add_done_callback(tasks.discard)


async def sample_world(request: web.Request) -> web.StreamResponse:
    path = request.app[CONFIG_KEY].sample_world
    if path is None or not path.is_file():
        raise web.HTTPNotFound(text="no sample world configured")
    return web.FileResponse(path, headers={"Content-Type": "application/json"})


async def get_session(request: web.Request) -> web.Response:
    owner = _owner(request)
    manager = request.app[MANAGER_KEY]
    try:
        session = manager.get(request.match_info["session_id"], owner)
    except GatewayError as exc:
        return _error(exc)
    return web.json_response(session.to_public(manager.clock()))


async def delete_session(request: web.Request) -> web.Response:
    owner = _owner(request)
    manager = request.app[MANAGER_KEY]
    try:
        session = manager.get(request.match_info["session_id"], owner)
    except GatewayError as exc:
        return _error(exc)
    await manager.end(session, "user_ended")
    return web.json_response(session.to_public(manager.clock()))


async def issue_ticket(request: web.Request) -> web.Response:
    owner = _owner(request)
    manager = request.app[MANAGER_KEY]
    try:
        session = manager.get(request.match_info["session_id"], owner)
        ticket = manager.issue_ticket(session)
    except GatewayError as exc:
        return _error(exc)
    return web.json_response(
        {"ticket": ticket, "expires_in": manager.limits.ticket_ttl}, status=201
    )


async def story_state(request: web.Request) -> web.Response:
    owner = _owner(request)
    manager = request.app[MANAGER_KEY]
    try:
        session = manager.get(request.match_info["session_id"], owner)
    except GatewayError as exc:
        return _error(exc)
    if session.handle is None:
        return web.json_response(
            {"error": {"code": "session_not_ready", "message": session.state.value}},
            status=409,
        )
    try:
        async with request.app[HTTP_KEY].get(
            session.handle.story_url, timeout=aiohttp.ClientTimeout(total=10)
        ) as upstream:
            body = await upstream.read()
            # Pass the server's own status and JSON through unchanged.
            return web.Response(
                status=upstream.status,
                body=body,
                content_type=upstream.content_type or "application/json",
            )
    except (aiohttp.ClientError, asyncio.TimeoutError):
        return web.json_response(
            {"error": {"code": "upstream_unreachable", "message": "pod did not answer"}},
            status=502,
        )


async def _pump(source, sink, direction: str) -> int | None:
    """Forward messages one at a time; return the close code seen, if any."""

    async for msg in source:
        if msg.type is WSMsgType.TEXT:
            await sink.send_str(msg.data)
        elif msg.type is WSMsgType.BINARY:
            await sink.send_bytes(msg.data)
        elif msg.type is WSMsgType.ERROR:
            log.info("%s websocket error: %s", direction, source.exception())
            break
        else:  # CLOSE / CLOSING / CLOSED
            break
    return source.close_code


def _valid_close_code(code: int | None) -> int:
    if code is None:
        return 1000
    if code in (1000, 1001) or 3000 <= code <= 4999 or 1007 <= code <= 1014:
        return code
    return 1000


async def _connect_upstream(app: web.Application, url: str, session):
    """Open the pod WebSocket, retrying transient proxy answers.

    Returns (websocket, None) or (None, failure_code). 409 means another
    player holds the pod and is final; 404/5xx and connection errors are
    retried until UPSTREAM_CONNECT_DEADLINE or until the session ends.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + UPSTREAM_CONNECT_DEADLINE
    attempt = 0
    while True:
        attempt += 1
        try:
            upstream = await asyncio.wait_for(
                app[HTTP_KEY].ws_connect(
                    url,
                    max_msg_size=UPSTREAM_MAX_MSG,
                    timeout=aiohttp.ClientWSTimeout(ws_receive=None, ws_close=10.0),
                ),
                UPSTREAM_ATTEMPT_TIMEOUT,
            )
            if attempt > 1:
                log.info("upstream websocket for %s connected on attempt %d", session.id, attempt)
            return upstream, None
        except aiohttp.WSServerHandshakeError as exc:
            if exc.status == 409:
                return None, "busy"
            failure = f"handshake_{exc.status}"
            retryable = exc.status in UPSTREAM_RETRY_STATUSES
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            failure, retryable = "unreachable", True
        if (not retryable or loop.time() + UPSTREAM_RETRY_DELAY > deadline
                or session.finished.is_set()):
            log.warning("upstream websocket for %s failed after %d attempts: %s",
                        session.id, attempt, failure)
            return None, failure
        await asyncio.sleep(UPSTREAM_RETRY_DELAY)


async def ws_proxy(request: web.Request) -> web.StreamResponse:
    manager = request.app[MANAGER_KEY]
    try:
        session = manager.consume_ticket(
            request.match_info["session_id"], request.query.get("ticket", "")
        )
    except SessionNotFound:
        raise web.HTTPUnauthorized(text="invalid or expired ticket")

    downstream = web.WebSocketResponse(heartbeat=30.0)
    await downstream.prepare(request)

    try:
        handle = manager.begin_play(session)
    except GatewayError as exc:
        await downstream.close(code=CLOSE_SESSION_NOT_READY, message=exc.code.encode())
        return downstream

    upstream, failure = await _connect_upstream(request.app, handle.ws_url, session)
    if upstream is None:
        busy = failure == "busy"
        manager.abort_play(session, failure)
        await downstream.close(
            code=CLOSE_UPSTREAM_BUSY if busy else CLOSE_UPSTREAM_UNREACHABLE,
            message=(b"upstream_busy" if busy else b"upstream_unreachable"),
        )
        return downstream

    up_task = asyncio.create_task(_pump(upstream, downstream, "upstream"))
    down_task = asyncio.create_task(_pump(downstream, upstream, "downstream"))
    end_task = asyncio.create_task(session.finished.wait())
    close_code: int | None = None
    try:
        done, pending = await asyncio.wait(
            {up_task, down_task, end_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if end_task in done:
            close_code = CLOSE_SESSION_ENDED
            await downstream.close(code=CLOSE_SESSION_ENDED, message=b"session_ended")
            await upstream.close()
        elif up_task in done and not up_task.cancelled() and up_task.exception() is None:
            close_code = up_task.result()
            await downstream.close(code=_valid_close_code(close_code))
        else:
            if down_task in done and not down_task.cancelled() and down_task.exception() is None:
                close_code = down_task.result()
            await upstream.close(code=_valid_close_code(close_code))
    finally:
        if not upstream.closed:
            await upstream.close()
        if not downstream.closed:
            await downstream.close()
        manager.finish_play(session, close_code)
    return downstream


async def _reaper(app: web.Application, interval: float, sweep_every: int) -> None:
    manager = app[MANAGER_KEY]
    tick = 0
    while True:
        await asyncio.sleep(interval)
        tick += 1
        try:
            await manager.reap()
            relay = app[QWEN_KEY]
            if relay is not None:
                relay.prune({s.id for s in manager.active()})
            if tick % sweep_every == 0:
                await manager.backend.sweep_orphans(manager.active_session_ids())
        except Exception:  # noqa: BLE001 - housekeeping must keep running
            log.exception("reaper iteration failed")


# -- play recordings ---------------------------------------------------------------

MAX_RECORDING_BYTES = 512 * 1024 * 1024


def _recording_keeper(client: aiohttp.ClientSession, manager: SessionManager):
    """Fetch a finished session's play.mp4 from its pod before release."""

    async def keep(session, handle) -> None:
        if not session.bundle_key:  # only world sessions carry the pod token
            return
        try:
            await store(session, handle)
        finally:
            await prune(session, handle)

    async def prune(session, handle) -> None:
        # Frames, wire payloads and play.mp4 stay on the network volume
        # otherwise (~750 MB a session); logs and jsonl records are kept.
        try:
            async with client.delete(
                handle.recording_prune_url,
                headers={"Authorization": f"Bearer {session.pod_token}"},
                timeout=aiohttp.ClientTimeout(total=60),
            ) as response:
                if response.status == 200:
                    body = await response.json()
                    log.info("session %s: pruned %s bytes on the pod",
                             session.id, body.get("removed_bytes"))
                else:
                    log.info("session %s: pod prune returned %s", session.id, response.status)
        except Exception as exc:  # noqa: BLE001 - best effort; the pod is released next
            log.warning("session %s: pod prune failed: %s", session.id, exc)

    async def store(session, handle) -> None:
        async with client.get(
            handle.recording_url,
            headers={"Authorization": f"Bearer {session.pod_token}"},
            timeout=aiohttp.ClientTimeout(total=150),
        ) as response:
            if response.status != 200:
                log.info("session %s: no recording (%s)", session.id, response.status)
                return
            # content.read(n) returns only what is buffered; read to the end.
            chunks, size = [], 0
            async for chunk in response.content.iter_chunked(1 << 20):
                size += len(chunk)
                if size > MAX_RECORDING_BYTES:
                    break
                chunks.append(chunk)
            data = b"".join(chunks)
            expected = response.content_length
            if (size > MAX_RECORDING_BYTES or not data
                    or (expected is not None and len(data) != expected)):
                log.warning("session %s: recording skipped (%d of %s bytes)",
                            session.id, size, expected)
                return
            try:
                frames = int(response.headers.get("X-Recording-Frames", "0"))
                fps = float(response.headers.get("X-Recording-Fps", "16"))
                seconds = round(frames / fps, 1) if frames and fps > 0 else None
            except ValueError:
                seconds = None
        recording_id = secrets.token_urlsafe(12)
        key = await manager.bundles.put_recording(recording_id, data)
        await asyncio.to_thread(manager.store.add_recording, {
            "id": recording_id, "owner": session.owner, "session_id": session.id,
            "world_title": session.world_title, "storage_key": key, "bytes": len(data),
            "seconds": seconds, "created_at": time.time(),
        })
        log.info("session %s: kept recording %s (%d bytes, %s s)",
                 session.id, recording_id, len(data), seconds)

    return keep


def _recording_view(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("id", "session_id", "world_title", "bytes", "seconds", "created_at")}


async def list_recordings(request: web.Request) -> web.Response:
    manager = request.app[MANAGER_KEY]
    if manager.store is None:
        return web.json_response({"recordings": []})
    rows = await asyncio.to_thread(manager.store.list_recordings, _owner(request))
    return web.json_response({"recordings": [_recording_view(r) for r in rows]})


async def get_recording(request: web.Request) -> web.Response:
    manager = request.app[MANAGER_KEY]
    row = (await asyncio.to_thread(manager.store.get_recording, _owner(request),
                                   request.match_info["recording_id"])
           if manager.store is not None else None)
    if row is None:
        return _problem(404, "recording_not_found", "no such recording")
    url = await manager.bundles.recording_url(row["storage_key"])
    return web.json_response({**_recording_view(row),
                              "url": url or f"/api/recordings/{row['id']}/video"})


async def recording_video(request: web.Request) -> web.StreamResponse:
    """Local bundle stores only; S3 recordings play from a presigned URL."""
    manager = request.app[MANAGER_KEY]
    row = (await asyncio.to_thread(manager.store.get_recording, _owner(request),
                                   request.match_info["recording_id"])
           if manager.store is not None else None)
    if row is None or not hasattr(manager.bundles, "root"):
        return _problem(404, "recording_not_found", "no such recording")
    return web.FileResponse(Path(manager.bundles.root) / row["storage_key"],
                            headers={"Content-Type": "video/mp4"})


async def delete_recording(request: web.Request) -> web.Response:
    manager = request.app[MANAGER_KEY]
    owner, recording_id = _owner(request), request.match_info["recording_id"]
    row = (await asyncio.to_thread(manager.store.get_recording, owner, recording_id)
           if manager.store is not None else None)
    if row is None:
        return _problem(404, "recording_not_found", "no such recording")
    await asyncio.to_thread(manager.store.delete_recording, owner, recording_id)
    try:
        await manager.bundles.delete_recording(row["storage_key"])
    except Exception as exc:  # noqa: BLE001 - the row is gone; the object expires by hand
        log.warning("recording %s: object delete failed: %s", recording_id, exc)
    return web.Response(status=204)


def create_app(
    manager: SessionManager,
    tokens: Mapping[str, str],
    *,
    reap_interval: float = 15.0,
    sweep_every: int = 20,
    http: aiohttp.ClientSession | None = None,
    config: GatewayConfig | None = None,
    qwen: QwenRelay | None = None,
    accounts: Accounts | None = None,
    lead_ins: LeadInService | None = None,
    authoring: AuthoringService | None = None,
    music: OpenRouterMusic | None = None,
) -> web.Application:
    if not tokens and accounts is None:
        raise ValueError("configure API tokens or accounts")
    config = config or GatewayConfig()
    app = web.Application(client_max_size=config.max_request_bytes)
    app[MANAGER_KEY] = manager
    app[TOKENS_KEY] = dict(tokens)
    app[CONFIG_KEY] = config
    app[QWEN_KEY] = qwen
    app[ACCOUNTS_KEY] = accounts
    # Without an author every edge gets a template cue (still VLM-confirmed).
    app[LEAD_INS_KEY] = lead_ins or LeadInService(store=manager.store)
    app[BACKGROUND_KEY] = set()
    app[LOGIN_FAILS_KEY] = {}
    app[AUTHORING_KEY] = authoring
    app[MUSIC_KEY] = music
    app[MUSIC_BUSY_KEY] = set()

    async def lifecycle(app: web.Application):
        client = http or aiohttp.ClientSession()
        app[HTTP_KEY] = client
        if manager.fetch is None:
            async def fetch(url: str) -> tuple[int, bytes]:
                async with client.get(
                    url, timeout=aiohttp.ClientTimeout(total=10), allow_redirects=False
                ) as response:
                    return response.status, await response.read()

            manager.fetch = fetch
        if manager.bundles is not None and manager.store is not None and manager.before_release is None:
            manager.before_release = _recording_keeper(client, manager)
        interrupted = manager.recover()
        if interrupted:
            log.warning("marked %d sessions from a previous run as failed", interrupted)
        # A restarted gateway has no memory of earlier pods; clean them first.
        try:
            await manager.backend.sweep_orphans(manager.active_session_ids())
        except Exception:  # noqa: BLE001
            log.exception("startup orphan sweep failed")
        reaper = asyncio.create_task(_reaper(app, reap_interval, sweep_every))
        if config.sample_world is not None and config.sample_world.is_file():
            # The web app's Lake Portal sends this same world inline.
            try:
                sample = json.loads(config.sample_world.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.exception("sample world is unreadable")
            else:
                _in_background(app, app[LEAD_INS_KEY].warm(sample))
        yield
        if authoring is not None:
            authoring.closing = True
        reaper.cancel()
        background = list(app[BACKGROUND_KEY])
        for task in background:
            task.cancel()
        await asyncio.gather(reaper, *background, return_exceptions=True)
        await manager.shutdown()
        if authoring is not None:
            await authoring.close()
        if http is None:
            await app[HTTP_KEY].close()

    app.cleanup_ctx.append(lifecycle)
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/play", play_page)
    app.router.add_get("/play/sample-world.json", sample_world)
    app.router.add_get("/api/sessions", list_sessions)
    app.router.add_get("/api/auth/config", auth_config)
    app.router.add_post("/api/auth/signup", signup)
    app.router.add_post("/api/auth/login", login)
    app.router.add_post("/api/auth/logout", logout)
    app.router.add_get("/api/me", me)
    app.router.add_get("/api/creation/config", creation_config)
    app.router.add_get("/api/creation-jobs", creation_jobs)
    app.router.add_post("/api/creation-jobs", creation_jobs)
    app.router.add_get("/api/creation-jobs/{job_id}", creation_jobs)
    app.router.add_post("/api/creation-jobs/{job_id}/retry", creation_jobs)
    app.router.add_get("/api/worlds", list_worlds)
    app.router.add_post("/api/worlds", create_world)
    app.router.add_get("/api/worlds/{world_id}", get_world)
    app.router.add_put("/api/worlds/{world_id}", update_world)
    app.router.add_delete("/api/worlds/{world_id}", delete_world)
    app.router.add_get("/api/worlds/{world_id}/music", world_music)
    app.router.add_get("/api/worlds/{world_id}/music/{scene_id}", world_music)
    app.router.add_put("/api/worlds/{world_id}/music/{scene_id}", world_music)
    app.router.add_post("/api/worlds/{world_id}/music/{scene_id}/generate", world_music)
    app.router.add_delete("/api/worlds/{world_id}/music/{scene_id}", world_music)
    app.router.add_get("/internal/pods/bundle", pod_bundle)
    app.router.add_post("/internal/qwen/propose", qwen_propose)
    app.router.add_post("/api/sessions", create_session)
    app.router.add_get("/api/sessions/{session_id}", get_session)
    app.router.add_delete("/api/sessions/{session_id}", delete_session)
    app.router.add_post("/api/sessions/{session_id}/ticket", issue_ticket)
    app.router.add_get("/api/sessions/{session_id}/story", story_state)
    app.router.add_get("/api/recordings", list_recordings)
    app.router.add_get("/api/recordings/{recording_id}", get_recording)
    app.router.add_get("/api/recordings/{recording_id}/video", recording_video)
    app.router.add_delete("/api/recordings/{recording_id}", delete_recording)
    app.router.add_get("/api/sessions/{session_id}/ws", ws_proxy)
    return app
