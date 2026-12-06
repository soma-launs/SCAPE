"""Bedrock Qwen director calls on behalf of GPU pods.

Replaces the developer-machine proxy (`scripts/run_local_qwen_director_proxy.py`
behind a reverse SSH tunnel). The pod's `HttpQwenDirector` posts the same
`{context, model_id}` body to `/internal/qwen/propose` with its session pod
token and gets the same `{proposal, call, audit}` answer, so wasd_server code
does not change. AWS credentials stay on the gateway (EC2 instance role).

One director instance per session: `BedrockQwenDirector` keeps `last_call`
state, and a pod only has one director request in flight at a time.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Callable, Mapping

from scape_story import EventProposal, director_context_from_wire

log = logging.getLogger("scape_gateway.qwen")

QWEN_MODEL_ID = "qwen.qwen3-vl-235b-a22b"

AuditSink = Callable[[Mapping[str, Any]], None]
DirectorFactory = Callable[[AuditSink], Any]


def bedrock_director_factory(
    *,
    region: str = "us-east-1",
    model_id: str = QWEN_MODEL_ID,
    read_timeout_seconds: int = 20,
    max_image_edge: int = 512,
) -> DirectorFactory:
    def factory(audit_sink: AuditSink):
        from scape_story import BedrockQwenDirector

        return BedrockQwenDirector.from_boto3(
            region_name=region,
            model_id=model_id,
            read_timeout_seconds=read_timeout_seconds,
            max_image_edge=max_image_edge,
            audit_sink=audit_sink,
        )

    return factory


OPENROUTER_PREFIX = "openrouter:"
LANDMARK_SPEC = "landmark-director"


def landmark_director_factory(*, region: str = "us-east-1") -> DirectorFactory:
    def factory(audit_sink: AuditSink):
        from .landmark_director import LandmarkDirector

        return LandmarkDirector.from_boto3(
            region_name=region, model_id=QWEN_MODEL_ID,
            read_timeout_seconds=20, max_image_edge=512, audit_sink=audit_sink)

    return factory


def openrouter_director_factory(
    model_id: str,
    api_key: str,
    *,
    read_timeout_seconds: int = 30,
    max_image_edge: int = 512,
    reasoning_effort: str | None = "low",
) -> DirectorFactory:
    """The same director prompt and schema, answered by an OpenRouter model.

    Reasoning effort is kept low for latency: Kimi K3 answers in ~2.6 s at low
    effort and ~12 s by default (2026-09-27).
    """

    def factory(audit_sink: AuditSink):
        from scape_story import BedrockQwenDirector
        from scape_story.openrouter import OpenRouterConverseClient

        client = OpenRouterConverseClient(
            api_key, timeout_seconds=read_timeout_seconds,
            reasoning={"effort": reasoning_effort} if reasoning_effort else None)
        return BedrockQwenDirector(client, model_id=model_id, max_image_edge=max_image_edge,
                                   audit_sink=audit_sink)

    return factory


CLOCK_PREFIX = "clock:"


class ClockDirector:
    """A director that reads the scene clock and never the frames.

    Study comparator for observer-gated transitions: it stages the scene's
    first authored edge once the scene is ``stage_after`` seconds old and
    commits it at ``commit_after``, claiming the edge's required observations
    unseen. Pods, controller, worlds and recording are the same as with the
    observer, so a session differs only in what decides the timing. Selected
    per session as "clock:<stage>:<commit>"; never a default.
    """

    def __init__(self, stage_after: float, commit_after: float, *,
                 audit_sink: AuditSink | None = None):
        if not 0 <= stage_after <= commit_after:
            raise ValueError("clock director needs 0 <= stage_after <= commit_after")
        self.stage_after = float(stage_after)
        self.commit_after = float(commit_after)
        self.model_id = f"{CLOCK_PREFIX}{stage_after:g}:{commit_after:g}"
        self.audit_sink = audit_sink
        self.last_call = None

    async def propose(self, context) -> EventProposal | None:
        from scape_story import DirectorCall, ProposalIntent

        scene = float(context.scene_seconds or 0.0)
        edge = context.allowed_edges[0] if context.allowed_edges else None
        intent = None
        if edge is not None:
            staged = context.active_lead_in_edge_id == edge.id
            if scene >= self.commit_after and (staged or not edge.lead_in_prompts):
                intent = ProposalIntent.COMMIT
            elif (scene >= self.stage_after and edge.lead_in_prompts
                    and context.active_lead_in_edge_id is None):
                intent = ProposalIntent.STAGE
        request_id = f"clock-{uuid.uuid4().hex}"
        decision = {None: "no_event", ProposalIntent.STAGE: "stage_edge",
                    ProposalIntent.COMMIT: "commit_edge"}[intent]
        observations = tuple(edge.required_observations) if intent == ProposalIntent.COMMIT else ()
        evidence = (f"scene clock {scene:.1f}s; frames not inspected",)
        self.last_call = DirectorCall(
            request_id=request_id, model_id=self.model_id, based_on_chunk=context.chunk_id,
            latency_ms=0, bedrock_request_id=None, usage={}, decision=decision,
            edge_id=edge.id if intent is not None else None,
            confidence=1.0 if intent is not None else 0.0,
            observations=observations, evidence=evidence)
        if self.audit_sink is not None:
            self.audit_sink({
                "request_id": request_id, "model_id": self.model_id, "status": "passed",
                "story_id": context.story_id, "current_node_id": context.current_node_id,
                "based_on_chunk": context.chunk_id, "scene_seconds": scene,
                "parsed_response": {"decision": decision,
                                    "edge_id": self.last_call.edge_id}})
        if intent is None:
            return None
        return EventProposal(
            request_id=request_id, current_node_id=context.current_node_id, edge_id=edge.id,
            confidence=1.0, event_id=edge.event_id, observations=observations,
            evidence=evidence, based_on_chunk=context.chunk_id, intent=intent)


def clock_director_factory(spec: str) -> DirectorFactory:
    """A factory for "clock:<stage seconds>:<commit seconds>"."""

    try:
        stage_after, commit_after = (float(part) for part in spec[len(CLOCK_PREFIX):].split(":"))
    except ValueError as exc:
        raise ValueError(f"{spec!r} is not clock:<stage seconds>:<commit seconds>") from exc
    ClockDirector(stage_after, commit_after)  # validate now, not at the first session

    def factory(audit_sink: AuditSink):
        return ClockDirector(stage_after, commit_after, audit_sink=audit_sink)

    return factory


ARRIVAL_SPEC = "arrival"
# "choose:<decision model>": the fork choice of the arrival gate without its commit check.
CHOOSE_SPEC = "choose"


def arrival_director_factory(*, region: str = "us-east-1", model_id: str = QWEN_MODEL_ID,
                             read_timeout_seconds: int = 20, check_model: str | None = None,
                             openrouter_key: str | None = None, check_commits: bool = True) -> DirectorFactory:
    """The Bedrock director with its commits held to the arrival check.

    `check_model` names an OpenRouter decision model that answers the check
    instead of the director's own model; "<model>@<p>" makes a look count as
    arrived when the model's probability of arrived-or-passed is at least p.
    "llm:<model>" has a generative OpenRouter model answer the scale as text.
    """

    threshold = None
    generative = bool(check_model) and check_model.startswith("llm:")
    if generative:
        check_model = check_model[len("llm:"):]
    if check_model and "@" in check_model:
        check_model, _, raw = check_model.rpartition("@")
        threshold = float(raw)
        if not 0.0 < threshold < 1.0:
            raise ValueError("arrival threshold must be between 0 and 1")

    if check_model and not openrouter_key:
        raise ValueError(f"arrival check by {check_model} needs an OpenRouter API key")

    base_factory = bedrock_director_factory(region=region, model_id=model_id,
                                            read_timeout_seconds=read_timeout_seconds)

    def factory(audit_sink: AuditSink):
        import boto3
        from botocore.config import Config

        from .arrival import ArrivalGate

        records: dict[str, Any] = {}

        def merged(record: Mapping[str, Any]) -> None:
            # One audit row per call: the director's own record, if it ran, plus the check.
            records.update(record)
            audit_sink(dict(records))

        client = boto3.client("bedrock-runtime", region_name=region, config=Config(
            read_timeout=read_timeout_seconds, connect_timeout=5, retries={"max_attempts": 1}))
        from .arrival import decision_checker, llm_checker

        checker = None
        if check_model and generative:
            checker = llm_checker(openrouter_key, check_model)
        elif check_model:
            checker = decision_checker(openrouter_key, check_model, threshold=threshold)
        return ArrivalGate(base_factory(merged), client.converse, model_id=model_id,
                           audit_sink=merged, on_call=records.clear, checker=checker,
                           check_commits=check_commits)

    return factory


def director_factory(spec: str, *, region: str = "us-east-1",
                     openrouter_key: str | None = None) -> DirectorFactory:
    """A factory for a director spec: a Bedrock model id, "openrouter:<model>",
    "clock:<stage seconds>:<commit seconds>", "landmark-director", "arrival",
    or "arrival:<decision model>"."""

    if spec == LANDMARK_SPEC:
        return landmark_director_factory(region=region)
    if spec == ARRIVAL_SPEC:
        return arrival_director_factory(region=region)
    if spec.startswith(ARRIVAL_SPEC + ":"):
        return arrival_director_factory(region=region, check_model=spec[len(ARRIVAL_SPEC) + 1:],
                                        openrouter_key=openrouter_key)
    if spec.startswith(CHOOSE_SPEC + ":"):
        return arrival_director_factory(region=region, check_model=spec[len(CHOOSE_SPEC) + 1:],
                                        openrouter_key=openrouter_key, check_commits=False)
    if spec.startswith(CLOCK_PREFIX):
        return clock_director_factory(spec)
    if spec.startswith(OPENROUTER_PREFIX):
        if not openrouter_key:
            raise ValueError(f"{spec} needs an OpenRouter API key")
        return openrouter_director_factory(spec[len(OPENROUTER_PREFIX):], openrouter_key)
    return bedrock_director_factory(region=region, model_id=spec)


def proposal_to_dict(proposal: EventProposal | None) -> dict[str, Any] | None:
    if proposal is None:
        return None
    return {
        "schema_version": 1,
        "request_id": proposal.request_id,
        "current_node_id": proposal.current_node_id,
        "edge_id": proposal.edge_id,
        "event_id": proposal.event_id,
        "intent": proposal.intent.value,
        "confidence": proposal.confidence,
        "observations": list(proposal.observations),
        "evidence": list(proposal.evidence),
        "based_on_chunk": proposal.based_on_chunk,
    }


def call_to_dict(call: Any) -> dict[str, Any]:
    return {
        "request_id": call.request_id,
        "model_id": call.model_id,
        "based_on_chunk": call.based_on_chunk,
        "latency_ms": call.latency_ms,
        "bedrock_request_id": call.bedrock_request_id,
        "usage": dict(call.usage),
        "decision": call.decision,
        "edge_id": call.edge_id,
        "confidence": call.confidence,
        "observations": list(call.observations),
        "evidence": list(call.evidence),
    }


class QwenRelay:
    """Per-session directors with a hard per-session call budget.

    ``factory`` serves the default model (``model_id``, which pods also send).
    ``options`` are further director specs a session may pick at creation
    (director A/B); the pod does not know, the gateway routes its calls.
    """

    def __init__(self, factory: DirectorFactory, *, model_id: str = QWEN_MODEL_ID,
                 max_calls_per_session: int = 200,
                 options: Mapping[str, DirectorFactory] | None = None):
        self.factory = factory
        self.model_id = model_id
        self.max_calls_per_session = max_calls_per_session
        self.options = dict(options or {})
        self._directors: dict[str, tuple[Any, list[Mapping[str, Any]]]] = {}
        self._calls: dict[str, int] = {}

    def accepts(self, director: str | None) -> bool:
        return director is None or director == self.model_id or director in self.options

    def forget(self, session_id: str) -> None:
        self._directors.pop(session_id, None)
        self._calls.pop(session_id, None)

    def prune(self, active_session_ids: set[str]) -> None:
        for session_id in set(self._directors) | set(self._calls):
            if session_id not in active_session_ids:
                self.forget(session_id)

    def calls(self, session_id: str) -> int:
        return self._calls.get(session_id, 0)

    async def propose(self, session_id: str, raw: Mapping[str, Any],
                      director: str | None = None,
                      hints: Mapping[str, Mapping[str, str]] | None = None) -> dict[str, Any]:
        """Run one director call. Raises ValueError for a bad request."""

        if raw.get("model_id") != self.model_id:
            raise ValueError("model_id does not match the gateway's Qwen model")
        if not self.accepts(director):
            raise ValueError(f"unknown director {director!r}")
        factory = self.options.get(director or "", self.factory)
        if self.calls(session_id) >= self.max_calls_per_session:
            raise OverflowError("per-session Qwen call budget exhausted")
        context = director_context_from_wire(raw["context"])
        entry = self._directors.get(session_id)
        if entry is None:
            audits: list[Mapping[str, Any]] = []
            director = factory(lambda record: audits.__setitem__(slice(None), [dict(record)]))
            entry = self._directors[session_id] = (director, audits)
        director, audits = entry
        audits.clear()
        if hints is not None and hasattr(director, "hints"):
            director.hints = hints
        self._calls[session_id] = self.calls(session_id) + 1
        proposal = await director.propose(context)
        if director.last_call is None:
            raise RuntimeError("Qwen call telemetry is missing")
        return {
            "proposal": proposal_to_dict(proposal),
            "call": call_to_dict(director.last_call),
            "audit": audits[-1] if audits else None,
        }
