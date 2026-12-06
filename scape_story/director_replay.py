"""Synthetic, deterministic latency experiments using the production story policy.

No images, learned models, network requests, or wall-clock sleeps are used.
The cue oracle is an explicit assumption, never a measurement of visual success.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .contracts import DirectorContext, EventProposal, ProposalIntent, StoryGraph
from .controller import StoryController
from .live_director import resolve_live_director_decision


@dataclass(frozen=True)
class ReplaySettings:
    chunk_size: int = 1
    generation_fps: float = 5.0
    generation_chunk_ms: float | None = None
    playback_fps: float = 16.0
    duration_seconds: float = 15.0
    video_frames: int | None = None
    latency_seconds: float = 3.6
    min_call_interval_seconds: float = 2.0
    max_proposal_age_chunks: int = 8
    idle_advance_seconds: float = 5.0
    linear_advance_seconds: float = 12.0
    minimum_scene_seconds: float = 0.0
    input_mode: str = "continuous"

    def __post_init__(self) -> None:
        for name in ("chunk_size", "max_proposal_age_chunks"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.chunk_size < 1 or self.max_proposal_age_chunks < 0:
            raise ValueError("chunk_size must be positive and maximum age non-negative")
        if self.video_frames is not None:
            if isinstance(self.video_frames, bool) or not isinstance(self.video_frames, int) or self.video_frames < 1:
                raise ValueError("video_frames must be a positive integer")
            if (self.video_frames + 3) % (4 * self.chunk_size):
                raise ValueError("video_frames must end at a complete chunk: (frames + 3) % (4 * chunk_size) == 0")
        for name in (
            "generation_fps", "playback_fps", "duration_seconds",
            "latency_seconds", "min_call_interval_seconds", "idle_advance_seconds",
            "linear_advance_seconds", "minimum_scene_seconds", "generation_chunk_ms",
        ):
            value = getattr(self, name)
            if name == "generation_chunk_ms" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            if name not in {
                "latency_seconds", "min_call_interval_seconds", "minimum_scene_seconds",
            } and value == 0:
                raise ValueError(f"{name} must be positive")
        if self.input_mode not in {"continuous", "idle"}:
            raise ValueError("input_mode must be continuous or idle")


class _SyntheticPipe:
    def __init__(self, initial_prompt: str) -> None:
        self.prompt = initial_prompt

    def session_prepare_prompt(self, _session: Any, prompt: str) -> str:
        return prompt

    def session_apply_prepared_prompt(self, _session: Any, prompt: str) -> None:
        self.prompt = prompt


@dataclass
class _Session:
    chunk_size: int
    chunk_id: int = 0


def _oracle_proposal(
    context: DirectorContext, *, mode: str, cue_visible: bool,
    request_id: str, omit_observations: bool,
) -> EventProposal | None:
    if mode == "no_event" or len(context.allowed_edges) != 1:
        return None
    edge = context.allowed_edges[0]
    # The oracle supplies an authored route/cue assumption, not player-action
    # inference or branch planning. Non-lead-in edges use the host policy.
    if not edge.lead_in_prompts:
        return None
    if context.active_lead_in_edge_id is not None and not cue_visible:
        return None
    intent = (
        ProposalIntent.COMMIT if context.active_lead_in_edge_id is not None
        else ProposalIntent.STAGE
    )
    observations = (
        edge.required_observations
        if intent == ProposalIntent.COMMIT and not omit_observations else ()
    )
    return EventProposal(
        request_id=request_id, current_node_id=context.current_node_id,
        edge_id=edge.id, event_id=edge.event_id, confidence=1.0,
        observations=observations,
        evidence=("synthetic fixture assumption; no image was inspected",),
        based_on_chunk=context.chunk_id, intent=intent,
    )


def replay_story_director(
    fixture: Mapping[str, Any], settings: ReplaySettings,
) -> dict[str, Any]:
    """Run one bounded virtual session, retaining every event in time order.

    One request may be in flight. Results arriving at a boundary precede its
    control application. Generation of chunk k is observed at its completion;
    a decision about k can first apply before k+1. The first chunk emits
    4*chunk_size-3 frames, subsequent chunks 4*chunk_size. No warmup, network
    jitter, frame delivery queue, model cue delay, or rendering is simulated.
    """
    if not isinstance(fixture, Mapping):
        raise ValueError("replay fixture must be an object")
    if type(fixture.get("schema_version")) is not int or fixture["schema_version"] != 1 or fixture.get("provenance") != "synthetic":
        raise ValueError("replay fixture must explicitly declare schema_version=1 and synthetic provenance")
    graph = StoryGraph.from_dict(fixture["graph"])
    if any(edge.transition_mode.value != "prompt_only" for edge in graph.edges.values()):
        raise ValueError("synthetic replay supports prompt_only edges; anchor/KV behavior is not simulated")
    oracle = fixture.get("oracle", {})
    if not isinstance(oracle, Mapping):
        raise ValueError("oracle must be an object")
    mode = oracle.get("mode", "stage_then_commit")
    if mode not in {"stage_then_commit", "no_event"}:
        raise ValueError("oracle.mode must be stage_then_commit or no_event")
    cue_after = oracle.get("cue_after_stage_video_frames", 8)
    if isinstance(cue_after, bool) or not isinstance(cue_after, int) or cue_after < 0:
        raise ValueError("cue_after_stage_video_frames must be a non-negative integer")
    omit = oracle.get("omit_observations", False)
    if not isinstance(omit, bool):
        raise ValueError("omit_observations must be a boolean")
    latency_overrides = oracle.get("latency_by_decision_seconds", {})
    if not isinstance(latency_overrides, Mapping) or set(latency_overrides) - {"stage", "commit", "no_event"}:
        raise ValueError("latency_by_decision_seconds accepts stage, commit, no_event only")
    for value in latency_overrides.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("decision latency must be finite and non-negative")
    controller = StoryController(
        graph, initial_variables=fixture.get("initial_variables", {}),
        max_proposal_age_chunks=settings.max_proposal_age_chunks,
        sink_reanchor=False,
    )
    pipe = _SyntheticPipe(controller.initial_prompt)
    session = _Session(settings.chunk_size)
    controller.bind_session(pipe, session)
    target_frames = settings.video_frames or math.ceil(settings.duration_seconds * settings.playback_fps)
    max_chunks = math.ceil((target_frames + 3) / (4 * settings.chunk_size))
    if max_chunks > 100_000:
        raise ValueError("replay exceeds the 100,000 chunk event-trace limit")
    now_us = 0
    scene_started_us = 0
    generated_frames = 0
    stage_start_frames: dict[int, int] = {}
    in_flight: tuple[int, DirectorContext, EventProposal | None, str] | None = None
    last_request_us: int | None = None
    request_count = 0
    control_counts: Counter[str] = Counter()
    events: list[dict[str, Any]] = []

    def emit(kind: str, time_us: int, **payload: Any) -> None:
        events.append({"type": kind, "wall_seconds": round(time_us / 1_000_000, 6), **payload})

    def deliver(until_us: int, latest_completed_chunk: int) -> None:
        nonlocal in_flight
        if in_flight is None or in_flight[0] > until_us:
            return
        arrival_us, context, proposal, request_id = in_flight
        in_flight = None
        emit("director_result", arrival_us, request_id=request_id,
             observed_chunk=context.chunk_id,
             decision=(proposal.intent.value if proposal is not None else "no_event"))
        if not controller.is_director_context_current(context):
            emit("discarded_stale_context", arrival_us, request_id=request_id,
                 observed_chunk=context.chunk_id)
            return
        scene_seconds = (arrival_us - scene_started_us) / 1_000_000
        decision = resolve_live_director_decision(
            context, proposal,
            idle_seconds=(scene_seconds if settings.input_mode == "idle" else 0.0),
            idle_advance_seconds=settings.idle_advance_seconds,
            linear_advance_seconds=settings.linear_advance_seconds,
            scene_seconds=scene_seconds,
            minimum_scene_seconds=settings.minimum_scene_seconds,
            idle_based_on_chunk=max(context.chunk_id, latest_completed_chunk),
            idle_request_id=f"fallback-{request_id}",
        )
        emit("policy_result", arrival_us, request_id=request_id,
             source=decision.source, reason=decision.reason)
        if decision.proposal is not None:
            controller.submit(decision.proposal, observed_context=context)
            emit("queued_proposal", arrival_us,
                 request_id=decision.proposal.request_id,
                 observed_chunk=context.chunk_id,
                 based_on_chunk=decision.proposal.based_on_chunk,
                 intent=decision.proposal.intent.value)

    for chunk_id in range(max_chunks):
        session.chunk_id = chunk_id
        deliver(now_us, chunk_id - 1)
        control = controller.apply_next(pipe, session)
        if control is not None:
            emit("story_control", now_us, **control.to_dict())
            control_counts[control.code] += 1
            if control.status == "applied":
                scene_started_us = now_us
            if control.code == "lead_in_started":
                stage_start_frames[chunk_id] = generated_frames
        advanced = controller.maybe_advance_lead_in(pipe, session)
        if advanced is not None:
            emit("story_control", now_us, **advanced.to_dict())
            control_counts[advanced.code] += 1
        frame_count = 4 * settings.chunk_size - (3 if chunk_id == 0 else 0)
        duration_us = (
            round(settings.generation_chunk_ms * 1000)
            if settings.generation_chunk_ms is not None
            else round(frame_count / settings.generation_fps * 1_000_000)
        )
        if duration_us < 1:
            raise ValueError("generation duration is below replay clock resolution (one microsecond)")
        end_us = now_us + duration_us
        # While this chunk is being generated, only the preceding one is complete.
        deliver(end_us, chunk_id - 1)
        generated_frames += frame_count
        now_us = end_us
        emit("generated_chunk", now_us, chunk_id=chunk_id,
             frame_count=frame_count, total_video_frames=generated_frames,
             current_node_id=controller.engine.state.current_node_id,
             prompt=pipe.prompt)
        if in_flight is not None or controller.status()["pending_proposals"]:
            continue
        if last_request_us is not None and now_us - last_request_us < round(
            settings.min_call_interval_seconds * 1_000_000
        ):
            continue
        scene_seconds = (now_us - scene_started_us) / 1_000_000
        if scene_seconds < settings.minimum_scene_seconds:
            continue
        context = controller.director_context(chunk_id=chunk_id, scene_seconds=scene_seconds)
        if not context.allowed_edge_ids:
            continue
        cue_exposure = (
            generated_frames - stage_start_frames[context.lead_in_started_chunk]
            if context.lead_in_started_chunk is not None else 0
        )
        cue_visible = context.active_lead_in_edge_id is not None and cue_exposure >= cue_after
        request_count += 1
        request_id = f"synthetic-{request_count}"
        proposal = _oracle_proposal(
            context, mode=mode, cue_visible=cue_visible,
            request_id=request_id, omit_observations=omit,
        )
        decision_name = proposal.intent.value if proposal is not None else "no_event"
        latency = latency_overrides.get(decision_name, settings.latency_seconds)
        emit("director_request", now_us, request_id=request_id,
             observed_chunk=chunk_id, current_node_id=context.current_node_id,
             synthetic_cue_visible=cue_visible, cue_exposure_video_frames=cue_exposure,
             observations=list(proposal.observations) if proposal is not None else [],
             decision=decision_name, latency_seconds=latency,
             active_lead_in_edge_id=context.active_lead_in_edge_id)
        in_flight = (
            now_us + round(latency * 1_000_000),
            context, proposal, request_id,
        )
        last_request_us = now_us

    return {
        "schema_version": 1,
        "provenance": "synthetic",
        "fixture_name": fixture.get("name", "unnamed"),
        "settings": asdict(settings),
        "oracle": {"mode": mode, "cue_after_stage_video_frames": cue_after,
                   "omit_observations": omit,
                   "latency_by_decision_seconds": dict(latency_overrides)},
        "summary": {
            "generated_chunks": max_chunks, "generated_video_frames": generated_frames,
            "playback_seconds": generated_frames / settings.playback_fps,
            "simulated_wall_seconds": now_us / 1_000_000,
            "director_calls": request_count, "control_counts": dict(sorted(control_counts.items())),
            "accepted_graph_commits": control_counts["accepted"],
            "final_node_id": controller.engine.state.current_node_id,
            "visited_node_ids": list(controller.engine.state.visited_node_ids),
            "pending_proposals_at_horizon": controller.status()["pending_proposals"],
            "in_flight_at_horizon": in_flight is not None,
            "target_visual_success": "not_measured",
        },
        "authored_lead_in_budgets": {
            edge.id: {
                "stage_interval_video_frames": edge.lead_in.stage_interval_chunks * 4 * settings.chunk_size,
                "timeout_video_frames": edge.lead_in.timeout_chunks * 4 * settings.chunk_size,
                "stage_interval_playback_seconds": edge.lead_in.stage_interval_chunks * 4 * settings.chunk_size / settings.playback_fps,
                "timeout_playback_seconds": edge.lead_in.timeout_chunks * 4 * settings.chunk_size / settings.playback_fps,
            }
            for edge in graph.edges.values() if edge.lead_in is not None
        },
        "events": events,
    }
