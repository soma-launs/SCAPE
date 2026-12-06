"""Minimal RunPod GraphQL client for the SCAPE gateway orchestrator.

Standard library only, so experiment scripts can use it without the gateway's
aiohttp dependency. The API key is sent as a Bearer header and never placed in
URLs, exception messages, or return values.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

GRAPHQL_URL = "https://api.runpod.io/graphql"
H100_SXM = "NVIDIA H100 80GB HBM3"
DEFAULT_IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"

# RunPod reports exhausted capacity as a plain GraphQL error string. These
# fragments cover the messages observed on AP-IN-1 and the documented wording.
_CAPACITY_PATTERNS = (
    "no longer any instances available",
    "not enough free gpus",
    "no instances available",
    "insufficient capacity",
    "there are no gpus available",
)


class RunPodError(RuntimeError):
    """A RunPod API call failed for a reason other than capacity."""


class CapacityError(RunPodError):
    """RunPod has no machine matching the requested GPU/datacenter now."""


def load_api_key(env: Mapping[str, str] | None = None) -> str:
    """Read the key from RUNPOD_API_KEY or ~/.runpod/config.toml."""

    env = os.environ if env is None else env
    key = env.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    config = Path(env.get("RUNPOD_CONFIG", "~/.runpod/config.toml")).expanduser()
    if config.is_file():
        for line in config.read_text(encoding="utf-8").splitlines():
            match = re.match(r"""^\s*apikey\s*=\s*['"]?([^'"\s]+)['"]?\s*$""", line)
            if match:
                return match.group(1)
    raise RunPodError("RunPod API key not found (RUNPOD_API_KEY or ~/.runpod/config.toml)")


def _gql_string(value: str) -> str:
    return json.dumps(value)


@dataclass(frozen=True)
class PodSpec:
    """Everything needed to create one LingBot pod on a network volume."""

    name: str
    data_center_id: str
    network_volume_id: str | None
    gpu_type_id: str = H100_SXM
    image: str = DEFAULT_IMAGE
    container_disk_gb: int = 40
    volume_mount_path: str = "/workspace"
    ports: str = "8090/http,22/tcp"
    env: Mapping[str, str] = field(default_factory=dict)
    docker_args: str = ""
    # Public IP is only needed for direct SSH. Requiring it shrinks the set of
    # eligible hosts, which matters when H100 stock is already "Low".
    require_public_ip: bool = True

    def to_graphql_input(self) -> str:
        env_items = ", ".join(
            f"{{key: {_gql_string(k)}, value: {_gql_string(v)}}}"
            for k, v in sorted(self.env.items())
        )
        parts = [
            "cloudType: SECURE",
            "gpuCount: 1",
            f"gpuTypeId: {_gql_string(self.gpu_type_id)}",
            f"name: {_gql_string(self.name)}",
            f"imageName: {_gql_string(self.image)}",
            f"containerDiskInGb: {int(self.container_disk_gb)}",
            f"volumeMountPath: {_gql_string(self.volume_mount_path)}",
            f"ports: {_gql_string(self.ports)}",
            f"dataCenterId: {_gql_string(self.data_center_id)}",
            "startSsh: true",
            f"supportPublicIp: {'true' if self.require_public_ip else 'false'}",
            f"env: [{env_items}]",
        ]
        if self.network_volume_id:
            parts.append(f"networkVolumeId: {_gql_string(self.network_volume_id)}")
            parts.append("volumeInGb: 0")
        if self.docker_args:
            parts.append(f"dockerArgs: {_gql_string(self.docker_args)}")
        return "{" + ", ".join(parts) + "}"


@dataclass(frozen=True)
class PodStatus:
    id: str
    desired_status: str
    uptime_seconds: int | None
    public_ip: str | None
    ssh_port: int | None
    data_center_id: str | None

    @property
    def running(self) -> bool:
        return self.desired_status == "RUNNING" and self.uptime_seconds is not None

    def proxy_url(self, port: int = 8090) -> str:
        return f"https://{self.id}-{port}.proxy.runpod.net"

    @classmethod
    def from_graphql(cls, raw: Mapping[str, Any]) -> "PodStatus":
        runtime = raw.get("runtime") or {}
        public_ip = None
        ssh_port = None
        for port in runtime.get("ports") or []:
            if port.get("privatePort") == 22 and port.get("isIpPublic"):
                public_ip = port.get("ip")
                ssh_port = port.get("publicPort")
        machine = raw.get("machine") or {}
        return cls(
            id=raw["id"],
            desired_status=raw.get("desiredStatus") or "UNKNOWN",
            uptime_seconds=runtime.get("uptimeInSeconds") if runtime else None,
            public_ip=public_ip,
            ssh_port=ssh_port,
            data_center_id=machine.get("dataCenterId"),
        )


_POD_FIELDS = """
  id desiredStatus
  machine { dataCenterId }
  runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } }
"""


class RunPodClient:
    def __init__(self, api_key: str, *, url: str = GRAPHQL_URL, timeout: float = 30.0):
        if not api_key:
            raise RunPodError("empty RunPod API key")
        self._api_key = api_key
        self._url = url
        self._timeout = timeout

    @classmethod
    def from_environment(cls) -> "RunPodClient":
        return cls(load_api_key())

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "<redacted>")

    def query(self, document: str) -> dict[str, Any]:
        body = json.dumps({"query": document}).encode("utf-8")
        request = urllib.request.Request(
            self._url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "User-Agent": "scape-gateway/1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # GraphQL validation and some business errors arrive as HTTP 4xx
            # with a normal `errors` body; classify them the same way.
            detail = exc.read().decode("utf-8", "replace")
            try:
                payload = json.loads(detail)
            except ValueError:
                payload = None
            if not isinstance(payload, dict) or not payload.get("errors"):
                raise RunPodError(self._redact(f"HTTP {exc.code}: {detail[:500]}")) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RunPodError(self._redact(f"RunPod API unreachable: {exc}")) from None
        errors = payload.get("errors")
        if errors:
            message = "; ".join(str(err.get("message", err)) for err in errors)
            message = self._redact(message)
            lowered = message.lower()
            if any(pattern in lowered for pattern in _CAPACITY_PATTERNS):
                raise CapacityError(message)
            raise RunPodError(message)
        return payload.get("data") or {}

    # -- reads -----------------------------------------------------------------

    def current_spend_per_hr(self) -> float:
        return float(self.query("query { myself { currentSpendPerHr } }")["myself"]["currentSpendPerHr"])

    def list_pods(self) -> list[PodStatus]:
        data = self.query(f"query {{ myself {{ pods {{ {_POD_FIELDS} }} }} }}")
        return [PodStatus.from_graphql(p) for p in data["myself"]["pods"]]

    def get_pod(self, pod_id: str) -> PodStatus | None:
        data = self.query(f"query {{ pod(input: {{podId: {_gql_string(pod_id)}}}) {{ {_POD_FIELDS} }} }}")
        raw = data.get("pod")
        return PodStatus.from_graphql(raw) if raw else None

    def list_network_volumes(self) -> list[dict[str, Any]]:
        data = self.query("query { myself { networkVolumes { id name size dataCenterId } } }")
        return list(data["myself"]["networkVolumes"])

    def stock_status(self, gpu_type_id: str, data_center_id: str) -> str | None:
        data = self.query(
            "query { gpuTypes(input: {id: %s}) { lowestPrice(input: {gpuCount: 1, "
            "dataCenterId: %s, secureCloud: true}) { stockStatus } } }"
            % (_gql_string(gpu_type_id), _gql_string(data_center_id))
        )
        types = data.get("gpuTypes") or []
        if not types or not types[0].get("lowestPrice"):
            return None
        return types[0]["lowestPrice"].get("stockStatus")

    # -- writes (cost-bearing) -------------------------------------------------

    def create_network_volume(self, name: str, size_gb: int, data_center_id: str) -> dict[str, Any]:
        data = self.query(
            "mutation { createNetworkVolume(input: {name: %s, size: %d, dataCenterId: %s}) "
            "{ id name size dataCenterId } }"
            % (_gql_string(name), int(size_gb), _gql_string(data_center_id))
        )
        return dict(data["createNetworkVolume"])

    def deploy_pod(self, spec: PodSpec) -> str:
        data = self.query(
            "mutation { podFindAndDeployOnDemand(input: %s) { id desiredStatus } }"
            % spec.to_graphql_input()
        )
        pod = data.get("podFindAndDeployOnDemand")
        if not pod or not pod.get("id"):
            raise CapacityError(f"no pod returned for {spec.gpu_type_id} in {spec.data_center_id}")
        return str(pod["id"])

    def terminate_pod(self, pod_id: str) -> None:
        self.query(f"mutation {{ podTerminate(input: {{podId: {_gql_string(pod_id)}}}) }}")
