"""VLM provider boundary and the constrained Amazon Bedrock Qwen adapter."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

from .contracts import (
    DirectorContext,
    DirectorEdge,
    DirectorFrame,
    EventProposal,
    ProposalIntent,
)

QWEN3_VL_MODEL_ID = "qwen.qwen3-vl-235b-a22b"


class DirectorProvider(Protocol):
    async def propose(self, context: DirectorContext) -> EventProposal | None:
        """Return one constrained graph proposal without mutating runtime state."""


class ReplayDirector:
    """Deterministic provider for local tests and recorded VLM responses."""

    def __init__(self, proposals: list[EventProposal]) -> None:
        self._proposals = deque(proposals)

    async def propose(self, context: DirectorContext) -> EventProposal | None:
        del context
        return self._proposals.popleft() if self._proposals else None


class HttpQwenDirector:
    """Forward director observations to a trusted Bedrock proxy.

    This keeps AWS credentials off GPU workers. Two deployments are allowed:
    a loopback listener (reverse SSH tunnel to a developer machine), or the
    SCAPE gateway's `/internal/qwen` route over HTTPS, authenticated with the
    per-session pod token. Plain HTTP to a remote host is never allowed.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        model_id: str = QWEN3_VL_MODEL_ID,
        timeout_seconds: int = 20,
        audit_sink: Callable[[Mapping[str, Any]], None] | None = None,
        bearer_token: str | None = None,
    ) -> None:
        endpoint = endpoint.rstrip("/")
        loopback = endpoint.startswith(("http://127.0.0.1:", "http://localhost:"))
        if not loopback and not (endpoint.startswith("https://") and bearer_token):
            raise ValueError(
                "Qwen proxy endpoint must be loopback-only, or https with a bearer token"
            )
        self.bearer_token = bearer_token
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.endpoint = endpoint
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        self.audit_sink = audit_sink
        self.last_call: DirectorCall | None = None

    async def propose(self, context: DirectorContext) -> EventProposal | None:
        if not context.allowed_edge_ids:
            return None
        if not context.keyframes:
            raise ValueError("Qwen director requires at least one keyframe")
        try:
            from aiohttp import ClientSession, ClientTimeout
        except ImportError as exc:
            raise RuntimeError("HttpQwenDirector requires aiohttp") from exc
        payload = {
            "context": director_context_to_wire(context),
            "model_id": self.model_id,
        }
        timeout = ClientTimeout(total=self.timeout_seconds)
        headers = (
            {"Authorization": f"Bearer {self.bearer_token}"} if self.bearer_token else None
        )
        async with ClientSession(timeout=timeout) as client:
            async with client.post(
                f"{self.endpoint}/propose", json=payload, headers=headers
            ) as response:
                body = await response.json()
                if response.status != 200:
                    raise RuntimeError(
                        f"Qwen proxy failed ({response.status}): {body.get('error')}"
                    )
        audit = body.get("audit")
        if isinstance(audit, Mapping) and self.audit_sink is not None:
            self.audit_sink(audit)
        call = body.get("call")
        if not isinstance(call, Mapping):
            raise RuntimeError("Qwen proxy response is missing call telemetry")
        self.last_call = DirectorCall(
            request_id=str(call["request_id"]),
            model_id=str(call["model_id"]),
            based_on_chunk=int(call["based_on_chunk"]),
            latency_ms=int(call["latency_ms"]),
            bedrock_request_id=call.get("bedrock_request_id"),
            usage=dict(call.get("usage", {})),
            decision=str(call["decision"]),
            edge_id=call.get("edge_id"),
            confidence=float(call["confidence"]),
            observations=tuple(call.get("observations", [])),
            evidence=tuple(call.get("evidence", [])),
        )
        proposal = body.get("proposal")
        return EventProposal.from_dict(proposal) if proposal is not None else None


def director_context_to_wire(context: DirectorContext) -> dict[str, Any]:
    return {
        "story_id": context.story_id,
        "current_node_id": context.current_node_id,
        "chunk_id": context.chunk_id,
        "observation_epoch": context.observation_epoch,
        "allowed_edge_ids": list(context.allowed_edge_ids),
        "state": dict(context.state),
        "current_node_title": context.current_node_title,
        "current_node_prompt": context.current_node_prompt,
        "current_player_goal": context.current_player_goal,
        "scene_seconds": context.scene_seconds,
        "idle_seconds": context.idle_seconds,
        "recent_actions": list(context.recent_actions),
        "active_lead_in_edge_id": context.active_lead_in_edge_id,
        "lead_in_stage": context.lead_in_stage,
        "lead_in_started_chunk": context.lead_in_started_chunk,
        "lead_in_final_stage": context.lead_in_final_stage,
        "lead_in_final_stage_started_chunk": (
            context.lead_in_final_stage_started_chunk
        ),
        "lead_in_final_stage_generated_chunks": (
            context.lead_in_final_stage_generated_chunks
        ),
        "lead_in_fresh_keyframe_count": context.lead_in_fresh_keyframe_count,
        "lead_in_recheck": context.lead_in_recheck,
        "allowed_edges": [
            {
                "id": edge.id,
                "target_node_id": edge.target_node_id,
                "event_id": edge.event_id,
                "required_observations": list(edge.required_observations),
                "min_confidence": edge.min_confidence,
                "trigger_type": edge.trigger_type,
                "target_title": edge.target_title,
                "target_prompt": edge.target_prompt,
                "lead_in_prompts": list(edge.lead_in_prompts),
                "lead_in_min_confidence": edge.lead_in_min_confidence,
                "transition_mode": edge.transition_mode,
            }
            for edge in context.allowed_edges
        ],
        "keyframes": [
            {
                "chunk_id": frame.chunk_id,
                "mime_type": frame.mime_type,
                "image_base64": base64.b64encode(frame.image_bytes).decode("ascii"),
            }
            for frame in context.keyframes
        ],
    }


def director_context_from_wire(raw: Mapping[str, Any]) -> DirectorContext:
    return DirectorContext(
        story_id=str(raw["story_id"]),
        current_node_id=str(raw["current_node_id"]),
        chunk_id=int(raw["chunk_id"]),
        observation_epoch=raw.get("observation_epoch", 0),
        allowed_edge_ids=tuple(raw["allowed_edge_ids"]),
        state=dict(raw.get("state", {})),
        current_node_title=raw.get("current_node_title"),
        current_node_prompt=raw.get("current_node_prompt"),
        current_player_goal=raw.get("current_player_goal"),
        scene_seconds=raw.get("scene_seconds"),
        idle_seconds=raw.get("idle_seconds"),
        recent_actions=tuple(raw.get("recent_actions", [])),
        active_lead_in_edge_id=raw.get("active_lead_in_edge_id"),
        lead_in_stage=raw.get("lead_in_stage"),
        lead_in_started_chunk=raw.get("lead_in_started_chunk"),
        lead_in_final_stage=raw.get("lead_in_final_stage", False),
        lead_in_final_stage_started_chunk=raw.get(
            "lead_in_final_stage_started_chunk"
        ),
        lead_in_final_stage_generated_chunks=raw.get(
            "lead_in_final_stage_generated_chunks", 0
        ),
        lead_in_fresh_keyframe_count=raw.get(
            "lead_in_fresh_keyframe_count", 0
        ),
        lead_in_recheck=raw.get("lead_in_recheck", False),
        allowed_edges=tuple(
            DirectorEdge(
                id=str(edge["id"]),
                target_node_id=str(edge["target_node_id"]),
                event_id=edge.get("event_id"),
                required_observations=tuple(edge.get("required_observations", [])),
                min_confidence=float(edge["min_confidence"]),
                trigger_type=str(edge.get("trigger_type", "visual_observation")),
                target_title=edge.get("target_title"),
                target_prompt=edge.get("target_prompt"),
                lead_in_prompts=tuple(edge.get("lead_in_prompts", [])),
                lead_in_min_confidence=edge.get("lead_in_min_confidence"),
                transition_mode=str(
                    edge.get("transition_mode", "prompt_only")
                ),
            )
            for edge in raw.get("allowed_edges", [])
        ),
        keyframes=tuple(
            DirectorFrame(
                chunk_id=int(frame["chunk_id"]),
                mime_type=str(frame.get("mime_type", "image/jpeg")),
                image_bytes=base64.b64decode(frame["image_base64"], validate=True),
            )
            for frame in raw.get("keyframes", [])
        ),
    )


class DirectorResponseError(RuntimeError):
    """The remote model returned a response that cannot become a proposal."""


@dataclass(frozen=True)
class DirectorCall:
    request_id: str
    model_id: str
    based_on_chunk: int
    latency_ms: int
    bedrock_request_id: str | None
    usage: Mapping[str, Any]
    decision: str
    edge_id: str | None
    confidence: float
    observations: tuple[str, ...]
    evidence: tuple[str, ...]


def director_decision_schema() -> dict[str, Any]:
    """Bedrock-compatible JSON Schema Draft 2020-12 subset."""

    return {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "enum": [
                    "no_event",
                    "stage_edge",
                    "commit_edge",
                    "propose_edge",
                ],
            },
            "edge_id": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
            },
            "confidence": {"type": "number"},
            "observations": {
                "type": "array",
                "items": {"type": "string"},
            },
            "evidence": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "decision",
            "edge_id",
            "confidence",
            "observations",
            "evidence",
        ],
        "additionalProperties": False,
    }


class BedrockQwenDirector:
    """Asynchronously observe keyframes without mutating the story runtime.

    The host owns the request id, node id, chunk id, and event id. Qwen may
    only return a constrained action and one of the authored edge ids.
    """

    def __init__(
        self,
        client: Any,
        *,
        model_id: str = QWEN3_VL_MODEL_ID,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        max_image_edge: int | None = 512,
        audit_sink: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        # None leaves the output length to the model. The answer is ~70-200
        # tokens, and a cap only cut reasoning models off before it.
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if max_image_edge is not None and max_image_edge <= 0:
            raise ValueError("max_image_edge must be positive or None")
        self._client = client
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_image_edge = max_image_edge
        self.audit_sink = audit_sink
        self.last_call: DirectorCall | None = None

    @classmethod
    def from_boto3(
        cls,
        *,
        region_name: str = "us-east-1",
        model_id: str = QWEN3_VL_MODEL_ID,
        read_timeout_seconds: int = 15,
        max_image_edge: int | None = 512,
        audit_sink: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> "BedrockQwenDirector":
        try:
            import boto3
            from botocore.config import Config
        except ImportError as exc:
            raise RuntimeError(
                "BedrockQwenDirector requires boto3; install project requirements"
            ) from exc
        client = boto3.client(
            "bedrock-runtime",
            region_name=region_name,
            config=Config(
                connect_timeout=5,
                read_timeout=read_timeout_seconds,
                retries={"max_attempts": 2, "mode": "standard"},
            ),
        )
        return cls(
            client,
            model_id=model_id,
            max_image_edge=max_image_edge,
            audit_sink=audit_sink,
        )

    async def propose(self, context: DirectorContext) -> EventProposal | None:
        if not context.allowed_edge_ids:
            return None
        if not context.keyframes:
            raise ValueError("Qwen director requires at least one keyframe")
        return await asyncio.to_thread(self._propose_sync, context)

    def _propose_sync(self, context: DirectorContext) -> EventProposal | None:
        request_id = f"qwen-{uuid.uuid4().hex}"
        request = self.build_request(context)
        started = time.monotonic()
        audit_request = {
            "request_id": request_id,
            "model_id": self.model_id,
            "story_id": context.story_id,
            "current_node_id": context.current_node_id,
            "based_on_chunk": context.chunk_id,
            "system_prompt": self._system_prompt(),
            "user_prompt": self._user_prompt(context),
            "inference_config": dict(request["inferenceConfig"]),
            "output_config": request["outputConfig"],
            "keyframes": [
                {
                    "chunk_id": frame.chunk_id,
                    "mime_type": frame.mime_type,
                    "bytes": len(frame.image_bytes),
                    "sha256": hashlib.sha256(frame.image_bytes).hexdigest(),
                }
                for frame in sorted(
                    context.keyframes,
                    key=lambda item: item.chunk_id,
                )
            ],
        }
        try:
            response = self._client.converse(**request)
        except Exception as exc:
            if self.audit_sink is not None:
                self.audit_sink(
                    {
                        **audit_request,
                        "status": "provider_error",
                        "latency_ms": round(
                            (time.monotonic() - started) * 1000
                        ),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            raise
        latency_ms = round((time.monotonic() - started) * 1000)
        raw_content = response.get("output", {}).get("message", {}).get(
            "content", []
        )
        raw_text = next(
            (
                item.get("text")
                for item in raw_content
                if isinstance(item, Mapping) and "text" in item
            ),
            None,
        )
        try:
            decision = self._parse_response(response)
        except Exception as exc:
            if self.audit_sink is not None:
                self.audit_sink(
                    {
                        **audit_request,
                        "status": "response_error",
                        "latency_ms": latency_ms,
                        "bedrock_request_id": response.get(
                            "ResponseMetadata", {}
                        ).get("RequestId"),
                        "usage": dict(response.get("usage", {})),
                        "raw_response_text": raw_text,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            raise
        self.last_call = DirectorCall(
            request_id=request_id,
            model_id=self.model_id,
            based_on_chunk=context.chunk_id,
            latency_ms=latency_ms,
            bedrock_request_id=(
                response.get("ResponseMetadata", {}).get("RequestId")
                if isinstance(response, Mapping)
                else None
            ),
            usage=dict(response.get("usage", {})),
            decision=decision["decision"],
            edge_id=decision["edge_id"],
            confidence=decision["confidence"],
            observations=tuple(decision["observations"]),
            evidence=tuple(decision["evidence"]),
        )
        if self.audit_sink is not None:
            self.audit_sink(
                {
                    **audit_request,
                    "status": "passed",
                    "latency_ms": latency_ms,
                    "bedrock_request_id": self.last_call.bedrock_request_id,
                    "usage": dict(self.last_call.usage),
                    "raw_response_text": raw_text,
                    "parsed_response": decision,
                }
            )
        if decision["decision"] == "no_event":
            return None

        edge_id = decision["edge_id"]
        if edge_id not in context.allowed_edge_ids:
            raise DirectorResponseError(
                f"Qwen proposed edge {edge_id!r}, allowed: "
                f"{context.allowed_edge_ids!r}"
            )
        edge = next(
            (item for item in context.allowed_edges if item.id == edge_id),
            None,
        )
        intent = (
            ProposalIntent.STAGE
            if decision["decision"] == "stage_edge"
            else ProposalIntent.COMMIT
        )
        if intent == ProposalIntent.STAGE and (
            edge is None or not edge.lead_in_prompts
        ):
            raise DirectorResponseError(
                f"Qwen tried to stage edge {edge_id!r} without an authored lead-in"
            )
        # A stage decision deliberately does not claim that the future cue is
        # already visible. An edge choice is not evidence: preserve the actual
        # reported observations so the engine can reject missing canonical ids.
        # Never manufacture all required facts from the chosen edge.
        observations = (
            tuple(decision["observations"])
            if intent == ProposalIntent.COMMIT
            else ()
        )
        return EventProposal(
            request_id=request_id,
            current_node_id=context.current_node_id,
            edge_id=edge_id,
            event_id=edge.event_id if edge is not None else None,
            confidence=decision["confidence"],
            observations=observations,
            evidence=tuple(decision["evidence"]),
            based_on_chunk=context.chunk_id,
            intent=intent,
        )

    def build_request(self, context: DirectorContext) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"text": self._user_prompt(context)}]
        for frame in sorted(context.keyframes, key=lambda item: item.chunk_id):
            image_format, image_bytes = self._prepare_image(
                frame.image_bytes,
                frame.mime_type,
            )
            content.append(
                {
                    "image": {
                        "format": image_format,
                        "source": {"bytes": image_bytes},
                    }
                }
            )
        return {
            "modelId": self.model_id,
            "system": [{"text": self._system_prompt()}],
            "messages": [{"role": "user", "content": content}],
            "inferenceConfig": {
                "temperature": self.temperature,
                **({"maxTokens": self.max_tokens} if self.max_tokens is not None else {}),
            },
            "outputConfig": {
                "textFormat": {
                    "type": "json_schema",
                    "structure": {
                        "jsonSchema": {
                            "schema": json.dumps(
                                director_decision_schema(),
                                separators=(",", ":"),
                            ),
                            "name": "scape_event_decision",
                            "description": (
                                "A constrained visual event decision for one "
                                "authored story graph node"
                            ),
                        }
                    },
                }
            },
        }

    @staticmethod
    def _system_prompt() -> str:
        return (
            "You are the transition director for a first-person interactive world. "
            "Images are chronological and recent_actions are trusted host input logs. "
            "In these logs, keys w/s request forward/backward movement and a/d request "
            "lateral movement. mouse values request view rotation only; mouse-only "
            "input is not evidence of forward movement or approach. Input requests "
            "alone do not prove that a destination or cue has become visible. "
            "You have two separate actions. stage_edge keeps the current story node but "
            "asks the world model to introduce an authored lead-in cue. commit_edge "
            "actually moves to the target node. When no lead-in is active, use "
            "stage_edge only for an edge with lead_in_prompts and only when the current "
            "beat has matured, the player's movement supports that route, and this is "
            "the intended branch. Do not claim its future cue is already visible. "
            "Treat active_lead_in_edge_id as authoritative host state: a non-null value "
            "means the lead-in prompt is already applied. lead_in_stage is a zero-based "
            "prompt index; 0 is the first active stage, not an inactivity flag, visibility "
            "score, or confidence level. While a lead-in is active, consider only that "
            "edge and never return stage_edge. Repeating stage_edge does not advance, "
            "strengthen, or restart the cue; the host manages progression and timeout. "
            "lead_in_minimum_confidence applies only to initially requesting stage_edge. "
            "For an active lead-in, use commit_edge only when every required observation "
            "is visibly present in the newest keyframes and confidence meets the edge's "
            "minimum_confidence. Every part of a compound required observation must "
            "be clearly visible; a partial cue, a suggested shape, or the authored "
            "lead-in/target description is insufficient evidence. If any required "
            "part is absent or ambiguous, return no_event even if other parts match. "
            "Edges "
            "without lead-in use commit_edge directly. For visual_observation triggers, "
            "require visible evidence. For "
            "player_action triggers, combine input logs with visible approach evidence; "
            "walking through a door or portal is first-person and does not require a "
            "visible player body. For objective_complete triggers, use the current goal "
            "and propose when its visible endpoint has been reached. For a unique "
            "automatic edge, propose once the current scene is stably established in "
            "the latest keyframes. Copy every satisfied canonical required_observation "
            "id exactly into observations for commit_edge. Never invent an edge, cue, "
            "or observation. propose_edge is legacy-compatible with commit_edge, but "
            "prefer the explicit stage_edge and commit_edge decisions."
        )

    @staticmethod
    def _user_prompt(context: DirectorContext) -> str:
        edges = [
            {
                "edge_id": edge.id,
                "target_node_id": edge.target_node_id,
                "event_id": edge.event_id,
                "trigger_type": edge.trigger_type,
                "required_observations": list(edge.required_observations),
                "minimum_confidence": edge.min_confidence,
                "target_title": edge.target_title,
                "target_visual": edge.target_prompt,
                "lead_in_prompts": list(edge.lead_in_prompts),
                "lead_in_minimum_confidence": edge.lead_in_min_confidence,
            }
            for edge in context.allowed_edges
        ]
        if not edges:
            edges = [{"edge_id": edge_id} for edge_id in context.allowed_edge_ids]
        facts = {
            "story_id": context.story_id,
            "current_node_id": context.current_node_id,
            "latest_chunk_id": context.chunk_id,
            "state": dict(context.state),
            "current_node_title": context.current_node_title,
            "current_scene_visual": context.current_node_prompt,
            "current_player_goal": context.current_player_goal,
            "scene_seconds": context.scene_seconds,
            "idle_seconds": context.idle_seconds,
            "active_lead_in_edge_id": context.active_lead_in_edge_id,
            "lead_in_stage": context.lead_in_stage,
            "lead_in_started_chunk": context.lead_in_started_chunk,
            "recent_actions": list(context.recent_actions),
            "allowed_edges": edges,
            "image_chunk_ids": [
                frame.chunk_id
                for frame in sorted(
                    context.keyframes,
                    key=lambda item: item.chunk_id,
                )
            ],
        }
        return (
            "Assess whether an allowed transition is supported by the chronological "
            "keyframes and recent host input. Context:\n"
            + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
        )

    def _prepare_image(self, image_bytes: bytes, mime_type: str) -> tuple[str, bytes]:
        formats = {
            "image/jpeg": "jpeg",
            "image/jpg": "jpeg",
            "image/png": "png",
            "image/gif": "gif",
            "image/webp": "webp",
        }
        try:
            image_format = formats[mime_type.lower()]
        except KeyError as exc:
            raise ValueError(f"unsupported keyframe mime type: {mime_type}") from exc
        if self.max_image_edge is None:
            return image_format, image_bytes

        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(
                "image resizing requires Pillow; install project requirements"
            ) from exc
        with Image.open(io.BytesIO(image_bytes)) as image:
            image = image.convert("RGB")
            image.thumbnail((self.max_image_edge, self.max_image_edge))
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=80, optimize=True)
        return "jpeg", output.getvalue()

    @staticmethod
    def _parse_response(response: Mapping[str, Any]) -> dict[str, Any]:
        try:
            content = response["output"]["message"]["content"]
            text = next(item["text"] for item in content if "text" in item)
            raw = json.loads(text)
        except (KeyError, StopIteration, TypeError, json.JSONDecodeError) as exc:
            raise DirectorResponseError("invalid Bedrock structured response") from exc
        if not isinstance(raw, Mapping):
            raise DirectorResponseError("director response must be an object")
        expected = {"decision", "edge_id", "confidence", "observations", "evidence"}
        if set(raw) != expected:
            raise DirectorResponseError(
                f"director response fields must be {sorted(expected)}"
            )
        decision = raw["decision"]
        if decision not in {
            "no_event",
            "stage_edge",
            "commit_edge",
            "propose_edge",
        }:
            raise DirectorResponseError(f"invalid decision: {decision!r}")
        edge_id = raw["edge_id"]
        if decision != "no_event" and (
            not isinstance(edge_id, str) or not edge_id
        ):
            raise DirectorResponseError(f"{decision} requires edge_id")
        if decision == "no_event":
            # Qwen occasionally fills an allowed edge_id even while its
            # categorical decision is no_event. The conservative resolution
            # is to honor no_event and discard the unused edge, never to turn
            # the inconsistent response into a transition.
            edge_id = None
        confidence = raw["confidence"]
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise DirectorResponseError("confidence must be a number")
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            raise DirectorResponseError("confidence must be between 0 and 1")
        for field in ("observations", "evidence"):
            value = raw[field]
            if not isinstance(value, list) or not all(
                isinstance(item, str) and item for item in value
            ):
                raise DirectorResponseError(f"{field} must be an array of strings")
        return {
            "decision": decision,
            "edge_id": edge_id,
            "confidence": confidence,
            "observations": list(raw["observations"]),
            "evidence": list(raw["evidence"]),
        }
