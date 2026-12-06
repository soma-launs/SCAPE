"""GPU pod backends for the gateway.

A backend turns "I need a LingBot server" into a reachable base URL and later
releases it. `RunPodPodBackend` creates one pod per session on a network
volume and terminates it afterwards (scale-to-zero). `StaticPodBackend` points
at an already running server for local development and tests.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Mapping, Protocol, Sequence

from .runpod_api import CapacityError, PodSpec, RunPodClient, RunPodError

log = logging.getLogger("scape_gateway.pods")

ProgressCallback = Callable[[str, dict], None]

# Pods created by the gateway carry this prefix so an orphan sweep can find
# them after a gateway restart without touching anything else in the account.
POD_NAME_PREFIX = "scape-gw-"


def pod_name(session_id: str) -> str:
    """Pod name for a session, known before the pod id exists.

    The orphan sweep matches on this name, not on pod ids: a pod that is
    still starting has no id recorded on its session yet, and matching ids
    alone terminated such a pod mid-provisioning (seen in production,
    2026-09-23).
    """

    return f"{POD_NAME_PREFIX}{session_id[:12]}"


class ProvisionError(RuntimeError):
    code = "provision_failed"


class CapacityUnavailable(ProvisionError):
    code = "capacity_unavailable"


class ReadyTimeout(ProvisionError):
    code = "ready_timeout"


@dataclass(frozen=True)
class PodHandle:
    pod_id: str
    http_base: str

    @property
    def ws_url(self) -> str:
        base = self.http_base
        if base.startswith("https://"):
            base = "wss://" + base[len("https://"):]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://"):]
        return base.rstrip("/") + "/ws"

    @property
    def story_url(self) -> str:
        return self.http_base.rstrip("/") + "/api/story/state"

    @property
    def health_url(self) -> str:
        return self.http_base.rstrip("/") + "/api/health"

    @property
    def recording_url(self) -> str:
        return self.http_base.rstrip("/") + "/api/recording/latest.mp4"

    @property
    def recording_prune_url(self) -> str:
        return self.http_base.rstrip("/") + "/api/recording/latest"


class PodBackend(Protocol):
    async def acquire(
        self,
        session_id: str,
        progress: ProgressCallback,
        env: Mapping[str, str] | None = None,
    ) -> PodHandle: ...

    async def release(self, handle: PodHandle) -> None: ...

    async def sweep_orphans(self, active_session_ids: set[str]) -> list[str]: ...


def classify_readiness(status: int, body: bytes) -> bool:
    """True when the response can only have come from a warmed wasd_server.

    wasd_server starts listening only after pipeline load and compile warmup
    (it calls web.run_app last), so any of its own JSON answers means ready.
    Proxy error pages (RunPod returns 502/404 while the port is closed) must
    not count, so 404/409 are accepted only with the server's exact JSON.
    """

    if status == 200:
        return True
    if status not in (404, 409):
        return False
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    error = payload.get("error")
    if status == 409:
        return error == "no active player"
    return isinstance(error, str) and "--story-graph" in error


Fetcher = Callable[[str], Awaitable[tuple[int, bytes]]]


async def wait_until_ready(
    handle: PodHandle,
    fetch: Fetcher,
    *,
    timeout: float,
    interval: float = 5.0,
    progress: ProgressCallback | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> float:
    """Poll the story endpoint until the server answers; return seconds waited."""

    start = clock()
    # The RunPod proxy alternates 502 and timeouts while the port is closed;
    # report each status once so progress events stay readable.
    seen_statuses: set[int] = set()
    while True:
        try:
            status, body = await fetch(handle.story_url)
        except (OSError, asyncio.TimeoutError) as exc:
            status, body = -1, str(exc).encode()
        if classify_readiness(status, body):
            return clock() - start
        if status not in seen_statuses and progress is not None:
            progress("warming", {"probe_status": status})
        seen_statuses.add(status)
        if clock() - start >= timeout:
            raise ReadyTimeout(f"server not ready after {timeout:.0f}s (last status {status})")
        await sleep(interval)


@dataclass
class StaticPodBackend:
    """Use an already running server. Never creates or deletes anything."""

    http_base: str
    pod_id: str = "static"

    async def acquire(
        self,
        session_id: str,
        progress: ProgressCallback,
        env: Mapping[str, str] | None = None,
    ) -> PodHandle:
        if env and env.get("LINGBOT_BUNDLE_URL"):
            # A running server was started with a fixed graph; it cannot load this world.
            raise ProvisionError("the static backend cannot load per-session worlds")
        progress("pod_assigned", {"backend": "static"})
        return PodHandle(self.pod_id, self.http_base)

    async def release(self, handle: PodHandle) -> None:
        return None

    async def sweep_orphans(self, active_session_ids: set[str]) -> list[str]:
        return []


@dataclass(frozen=True)
class Region:
    data_center_id: str
    network_volume_id: str


@dataclass
class RunPodPodBackend:
    """One pod per session, created on a network volume, terminated on release."""

    client: RunPodClient
    regions: Sequence[Region]
    template: PodSpec
    running_timeout: float = 600.0
    poll_interval: float = 5.0
    terminate_attempts: int = 5
    _sleep: Callable[[float], Awaitable[None]] = field(default=asyncio.sleep, repr=False)

    async def _call(self, fn, *args):
        return await asyncio.to_thread(fn, *args)

    async def acquire(
        self,
        session_id: str,
        progress: ProgressCallback,
        env: Mapping[str, str] | None = None,
    ) -> PodHandle:
        if not self.regions:
            raise CapacityUnavailable("no regions configured")
        pod_id: str | None = None
        failures: list[str] = []
        for region in self.regions:
            spec = PodSpec(
                name=pod_name(session_id),
                data_center_id=region.data_center_id,
                network_volume_id=region.network_volume_id,
                gpu_type_id=self.template.gpu_type_id,
                image=self.template.image,
                container_disk_gb=self.template.container_disk_gb,
                volume_mount_path=self.template.volume_mount_path,
                ports=self.template.ports,
                env={**self.template.env, **(env or {})},
                docker_args=self.template.docker_args,
                require_public_ip=self.template.require_public_ip,
            )
            progress("pod_requested", {"region": region.data_center_id})
            try:
                pod_id = await self._call(self.client.deploy_pod, spec)
                break
            except CapacityError as exc:
                failures.append(region.data_center_id)
                progress("region_unavailable", {"region": region.data_center_id})
                log.warning("capacity unavailable in %s: %s", region.data_center_id, exc)
        if pod_id is None:
            raise CapacityUnavailable("no GPU capacity in " + ", ".join(failures))

        handle = PodHandle(pod_id, f"https://{pod_id}-8090.proxy.runpod.net")
        progress("pod_created", {"region": region.data_center_id})
        try:
            await self._wait_running(pod_id)
        except BaseException:
            await self.release(handle)
            raise
        progress("pod_running", {})
        return handle

    async def _wait_running(self, pod_id: str) -> None:
        deadline = time.monotonic() + self.running_timeout
        while time.monotonic() < deadline:
            status = await self._call(self.client.get_pod, pod_id)
            if status is not None and status.running:
                return
            await self._sleep(self.poll_interval)
        raise ProvisionError(f"pod {pod_id} did not reach RUNNING in {self.running_timeout:.0f}s")

    async def release(self, handle: PodHandle) -> None:
        for attempt in range(1, self.terminate_attempts + 1):
            try:
                await self._call(self.client.terminate_pod, handle.pod_id)
                log.info("terminated pod %s", handle.pod_id)
                return
            except RunPodError as exc:
                if "not found" in str(exc).lower():
                    log.info("pod %s was already gone", handle.pod_id)
                    return
                log.error("terminate %s failed (attempt %d): %s", handle.pod_id, attempt, exc)
                await self._sleep(min(30.0, 2.0 ** attempt))
        # Left running this pod keeps billing; the orphan sweep will retry.
        log.critical("pod %s could not be terminated; orphan sweep will retry", handle.pod_id)

    async def sweep_orphans(self, active_session_ids: set[str]) -> list[str]:
        keep = {pod_name(session_id) for session_id in active_session_ids}
        data = await self._call(
            self.client.query, "query { myself { pods { id name } } }"
        )
        terminated = []
        for pod in data["myself"]["pods"]:
            if pod["name"].startswith(POD_NAME_PREFIX) and pod["name"] not in keep:
                try:
                    await self._call(self.client.terminate_pod, pod["id"])
                    terminated.append(pod["id"])
                    log.warning("terminated orphan pod %s (%s)", pod["id"], pod["name"])
                except RunPodError as exc:
                    log.error("orphan terminate %s failed: %s", pod["id"], exc)
        return terminated
