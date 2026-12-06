"""Session lifecycle: one session owns at most one GPU pod.

    provisioning -> warming -> ready <-> playing
          \\            \\         \\
           +------------+---------+--> failed | ended

`ready` means the pod finished load + compile warmup and accepts `/ws`.
A WebSocket disconnect returns the session to `ready` so a reconnect reuses
the warm pod instead of paying the cold start again (the LingBot server
itself starts a fresh story on every `/ws`; there is no resume). Idle and
maximum-duration limits end the session and release the pod.
"""

from __future__ import annotations

import asyncio
import enum
import hmac
import json
import logging
import secrets
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping

from .pods import PodBackend, PodHandle, ProvisionError, wait_until_ready, Fetcher

if TYPE_CHECKING:
    from .bundles import BundleStore
    from .store import SessionStore
    from .worlds import WorldBundle

log = logging.getLogger("scape_gateway.sessions")


class SessionState(str, enum.Enum):
    PROVISIONING = "provisioning"
    WARMING = "warming"
    READY = "ready"
    PLAYING = "playing"
    ENDED = "ended"
    FAILED = "failed"


TERMINAL = {SessionState.ENDED, SessionState.FAILED}


class GatewayError(Exception):
    """An error with a stable product code for the app."""

    status = 400
    code = "bad_request"

    def __init__(self, message: str = ""):
        super().__init__(message or self.code)


class SessionLimitReached(GatewayError):
    status = 429
    code = "session_limit_reached"


class SessionNotFound(GatewayError):
    status = 404
    code = "session_not_found"


class SessionNotReady(GatewayError):
    status = 409
    code = "session_not_ready"


@dataclass
class Session:
    id: str
    owner: str
    created_at: float
    state: SessionState = SessionState.PROVISIONING
    updated_at: float = 0.0
    last_activity: float = 0.0
    handle: PodHandle | None = None
    error_code: str | None = None
    error_message: str | None = None
    end_reason: str | None = None
    ready_seconds: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    tickets: dict[str, float] = field(default_factory=dict)
    ws_active: bool = False
    task: asyncio.Task | None = field(default=None, repr=False)
    # Set once the session reaches a terminal state so a live proxy can close
    # the browser socket with a reason instead of an abrupt upstream drop.
    finished: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    # Authenticates this session's pod to /internal/* (bundle download, Qwen).
    pod_token: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    world: "WorldBundle | None" = field(default=None, repr=False)
    world_title: str | None = None
    world_id: str | None = None  # saved world identity for active-session recovery
    story_id: str | None = None
    scene_count: int | None = None
    bundle_key: str | None = None
    bundle_sha256: str | None = None
    # Director model for this session (None = the gateway default); A/B runs.
    director: str | None = None
    # edge id -> hint and exit landmark; outlives `world`, which is freed after upload.
    hints: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def to_public(self, now: float) -> dict[str, Any]:
        """What the app may see. Pod ids and URLs stay inside the gateway."""

        return {
            "session_id": self.id,
            "state": self.state.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "age_seconds": round(now - self.created_at, 1),
            "ready_seconds": self.ready_seconds,
            "error": (
                {"code": self.error_code, "message": self.error_message}
                if self.error_code else None
            ),
            "end_reason": self.end_reason,
            "director": self.director,
            "world_id": self.world_id,
            "world": (
                {"title": self.world_title, "story_id": self.story_id,
                 "scene_count": self.scene_count}
                if self.story_id else None
            ),
            "events": self.events[-20:],
        }

    def to_row(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "owner": self.owner,
            "state": self.state.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "pod_id": self.handle.pod_id if self.handle else None,
            "world_title": self.world_title,
            "story_id": self.story_id,
            "scene_count": self.scene_count,
            "bundle_key": self.bundle_key,
            "bundle_sha256": self.bundle_sha256,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "end_reason": self.end_reason,
            "ready_seconds": self.ready_seconds,
            "events_json": json.dumps(self.events, ensure_ascii=False),
        }


@dataclass
class SessionLimits:
    max_active_sessions: int = 2
    max_sessions_per_user: int = 1
    ready_timeout: float = 1500.0
    idle_timeout: float = 600.0
    max_session_seconds: float = 3600.0
    ticket_ttl: float = 120.0
    keep_finished: int = 100


class SessionManager:
    def __init__(
        self,
        backend: PodBackend,
        fetch: Fetcher | None = None,
        limits: SessionLimits | None = None,
        *,
        clock: Callable[[], float] = time.time,
        ready_poll_interval: float = 5.0,
        store: "SessionStore | None" = None,
        bundles: "BundleStore | None" = None,
        pod_env: Callable[[Session], Mapping[str, str]] | None = None,
        slow_host_ms: float | None = None,
        slow_host_retries: int = 2,
    ):
        self.backend = backend
        # A pod whose warmup chunks are slower than this is replaced before
        # the player gets it (same GPU name, ~2.7x slower hosts, 2026-09-27).
        self.slow_host_ms = slow_host_ms
        self.slow_host_retries = slow_host_retries
        # Called with (session, handle) after a played session ends and before
        # its pod is released (the gateway keeps the play recording).
        self.before_release: Callable[[Session, Any], Awaitable[None]] | None = None
        self._finishing: set[asyncio.Task] = set()
        self.fetch = fetch
        self.limits = limits or SessionLimits()
        self.clock = clock
        self.ready_poll_interval = ready_poll_interval
        self.store = store
        self.bundles = bundles
        self.pod_env = pod_env
        self._sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()

    def recover(self) -> int:
        """Mark sessions a previous gateway process left open as failed."""

        if self.store is None:
            return 0
        return len(self.store.interrupt_unfinished())

    # -- queries ---------------------------------------------------------------

    def get(self, session_id: str, owner: str | None = None) -> Session:
        session = self._sessions.get(session_id)
        if session is None or (owner is not None and session.owner != owner):
            # Same answer for "absent" and "someone else's" so ids leak nothing.
            raise SessionNotFound()
        return session

    def active(self) -> list[Session]:
        return [s for s in self._sessions.values() if s.state not in TERMINAL]

    def active_session_ids(self) -> set[str]:
        return {s.id for s in self.active()}

    # -- transitions -----------------------------------------------------------

    def _event(self, session: Session, name: str, detail: dict | None = None) -> None:
        now = self.clock()
        session.updated_at = now
        entry = {"at": round(now, 3), "event": name}
        if detail:
            entry.update(detail)
        session.events.append(entry)
        log.info("session %s: %s %s", session.id, name, detail or "")
        self._persist(session)

    def _persist(self, session: Session) -> None:
        if self.store is None:
            return
        try:
            self.store.save(session.to_row())
        except Exception:  # noqa: BLE001 - a full disk must not kill live sessions
            log.exception("could not persist session %s", session.id)

    def _set_state(self, session: Session, state: SessionState, **detail) -> None:
        session.state = state
        self._event(session, state.value, detail or None)

    def session_for_pod_token(self, token: str) -> Session:
        if token:
            for session in self.active():
                if hmac.compare_digest(session.pod_token, token):
                    return session
        raise SessionNotFound("unknown pod token")

    async def create(self, owner: str, *, world: "WorldBundle | None" = None,
                     director: str | None = None, world_id: str | None = None) -> Session:
        if world is not None and self.bundles is None:
            raise GatewayError("this gateway has no bundle store for worlds")
        async with self._lock:
            if len(self.active()) >= self.limits.max_active_sessions:
                raise SessionLimitReached(
                    f"{self.limits.max_active_sessions} GPU sessions already active"
                )
            # A logged-in person gets one GPU at a time; service tokens act for
            # many end users and are only bound by the global limit.
            mine = [s for s in self.active() if s.owner == owner]
            if owner.startswith("user:") and len(mine) >= self.limits.max_sessions_per_user:
                raise SessionLimitReached(
                    "you already have an active session; end it before starting another"
                )
            now = self.clock()
            session = Session(
                id=secrets.token_urlsafe(16),
                owner=owner,
                created_at=now,
                updated_at=now,
                last_activity=now,
                director=director,
                hints=dict(world.hints) if world is not None else {},
                world_id=world_id,
            )
            if world is not None:
                session.world = world
                session.world_title = world.title
                session.story_id = world.story_id
                session.scene_count = world.scene_count
                session.bundle_sha256 = world.sha256
            self._sessions[session.id] = session
            self._event(session, SessionState.PROVISIONING.value)
        session.task = asyncio.create_task(self._provision(session))
        self._trim_finished()
        return session

    async def _provision(self, session: Session) -> None:
        def progress(name: str, detail: dict) -> None:
            if session.state not in TERMINAL:
                self._event(session, name, detail)

        try:
            if session.world is not None:
                session.bundle_key = await self.bundles.put(session.id, session.world.data)
                session.world = None  # the store holds it now; free the memory
                progress("world_stored", {"scenes": session.scene_count})
            env = dict(self.pod_env(session)) if self.pod_env is not None else None
            for attempt in range(self.slow_host_retries + 1):
                session.handle = await self.backend.acquire(session.id, progress, env)
                if session.state in TERMINAL:  # ended while the pod was being created
                    await self._release(session)
                    return
                self._set_state(session, SessionState.WARMING)
                if self.fetch is None:
                    raise ProvisionError("gateway has no HTTP fetcher configured")
                waited = await wait_until_ready(
                    session.handle,
                    self.fetch,
                    timeout=self.limits.ready_timeout,
                    interval=self.ready_poll_interval,
                    progress=progress,
                )
                if session.state in TERMINAL:
                    return
                steady = await self._warmup_ms(session.handle)
                progress("host_speed", {"warmup_steady_ms": steady, "attempt": attempt + 1})
                if (self.slow_host_ms is None or steady is None
                        or steady <= self.slow_host_ms or attempt == self.slow_host_retries):
                    break
                progress("slow_host", {"warmup_steady_ms": steady, "attempt": attempt + 1})
                await self._release(session)
            session.ready_seconds = round(self.clock() - session.created_at, 1)
            session.last_activity = self.clock()
            self._set_state(session, SessionState.READY, warm_wait_seconds=round(waited, 1))
        except asyncio.CancelledError:
            raise
        except ProvisionError as exc:
            await self._fail(session, exc.code, str(exc))
        except Exception as exc:  # noqa: BLE001 - any failure must release the pod
            log.exception("provisioning %s crashed", session.id)
            await self._fail(session, "provision_failed", type(exc).__name__)

    async def _warmup_ms(self, handle) -> float | None:
        if self.slow_host_ms is None or self.fetch is None:
            return None
        # The proxy can drop a request right after the pod turns ready; one
        # silent miss let a 4.6 s/chunk pod through (2026-09-27), so retry.
        for attempt in range(3):
            if attempt:
                await asyncio.sleep(self.ready_poll_interval)
            try:
                status, body = await self.fetch(handle.health_url)
            except Exception:  # noqa: BLE001
                continue
            if status == 404:  # older pods have no /api/health
                return None
            if status != 200:
                continue
            try:
                value = json.loads(body).get("warmup_steady_ms")
            except (ValueError, AttributeError):
                return None
            return float(value) if isinstance(value, (int, float)) else None
        log.warning("health of %s was unreadable", handle.pod_id)
        return None

    async def _fail(self, session: Session, code: str, message: str) -> None:
        if session.state in TERMINAL:
            return
        session.error_code = code
        session.error_message = message
        self._set_state(session, SessionState.FAILED, code=code)
        session.finished.set()
        await self._release(session)

    async def _release(self, session: Session) -> None:
        handle, session.handle = session.handle, None
        if handle is not None:
            await self.backend.release(handle)

    async def end(self, session: Session, reason: str) -> None:
        if session.state in TERMINAL:
            return
        played = session.state in (SessionState.READY, SessionState.PLAYING)
        session.end_reason = reason
        self._set_state(session, SessionState.ENDED, reason=reason)
        session.finished.set()
        task = session.task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        if played and self.before_release is not None and session.handle is not None:
            # Keep the recording without making the player wait for it.
            handle, session.handle = session.handle, None
            finishing = asyncio.create_task(self._finish(session, handle))
            self._finishing.add(finishing)
            finishing.add_done_callback(self._finishing.discard)
            return
        await self._release(session)

    async def _finish(self, session: Session, handle) -> None:
        try:
            await asyncio.wait_for(self.before_release(session, handle), 180)
        except Exception as exc:  # noqa: BLE001 - the pod is released regardless
            log.warning("session %s: keeping the recording failed: %s: %s",
                        session.id, type(exc).__name__, exc)
        finally:
            await self.backend.release(handle)

    # -- WebSocket tickets -----------------------------------------------------

    def issue_ticket(self, session: Session) -> str:
        if session.state in TERMINAL:
            raise SessionNotReady(f"session is {session.state.value}")
        now = self.clock()
        session.tickets = {t: exp for t, exp in session.tickets.items() if exp > now}
        ticket = secrets.token_urlsafe(24)
        session.tickets[ticket] = now + self.limits.ticket_ttl
        return ticket

    def consume_ticket(self, session_id: str, ticket: str) -> Session:
        session = self._sessions.get(session_id)
        if session is None or not ticket:
            raise SessionNotFound()
        now = self.clock()
        for known, expires in list(session.tickets.items()):
            if hmac.compare_digest(known, ticket):
                del session.tickets[known]  # single use
                if expires <= now:
                    break
                return session
        raise SessionNotFound("invalid or expired ticket")

    def begin_play(self, session: Session) -> PodHandle:
        if session.state is not SessionState.READY or session.handle is None:
            raise SessionNotReady(f"session is {session.state.value}")
        if session.ws_active:
            raise SessionNotReady("session already has a connected player")
        session.ws_active = True
        session.last_activity = self.clock()
        self._set_state(session, SessionState.PLAYING)
        return session.handle

    def abort_play(self, session: Session, code: str) -> None:
        session.ws_active = False
        session.last_activity = self.clock()
        if session.state is SessionState.PLAYING:
            self._set_state(session, SessionState.READY, upstream=code)

    def finish_play(self, session: Session, close_code: int | None) -> None:
        session.ws_active = False
        session.last_activity = self.clock()
        if session.state is SessionState.PLAYING:
            self._set_state(session, SessionState.READY, close_code=close_code)

    def touch(self, session: Session) -> None:
        session.last_activity = self.clock()

    # -- housekeeping ----------------------------------------------------------

    async def reap(self) -> None:
        now = self.clock()
        for session in list(self.active()):
            if now - session.created_at > self.limits.max_session_seconds:
                await self.end(session, "max_duration")
            elif (
                session.state is SessionState.READY
                and not session.ws_active
                and now - session.last_activity > self.limits.idle_timeout
            ):
                await self.end(session, "idle_timeout")
        self._trim_finished()

    def _trim_finished(self) -> None:
        finished = sorted(
            (s for s in self._sessions.values() if s.state in TERMINAL),
            key=lambda s: s.updated_at,
        )
        for session in finished[: max(0, len(finished) - self.limits.keep_finished)]:
            del self._sessions[session.id]

    async def shutdown(self) -> None:
        for session in list(self.active()):
            await self.end(session, "gateway_shutdown")
        if self._finishing:  # recordings in flight still release their pods
            await asyncio.gather(*self._finishing, return_exceptions=True)
