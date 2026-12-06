"""Thread-safe proposal queue and chunk-boundary LingBot adapter."""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .contracts import (
    DirectorContext,
    DirectorEdge,
    DirectorFrame,
    EventProposal,
    ProposalIntent,
    StoryGraph,
    TransitionMode,
)
from .engine import StoryEngine, TransitionDecision, TransitionPlan


@dataclass(frozen=True)
class SubmissionResult:
    request_id: str
    queued: bool
    dropped_request_id: str | None = None


@dataclass(frozen=True)
class ControlResult:
    request_id: str
    status: str
    code: str
    reason: str
    source_node_id: str
    target_node_id: str | None = None
    edge_id: str | None = None
    transition_mode: str | None = None
    applied_before_chunk: int | None = None
    intent: str | None = None
    lead_in_stage: int | None = None
    prompt_key: str | None = None
    lead_in_elapsed_seconds: float | None = None
    lead_in_effective_seconds: float | None = None
    recent_visual_chunks: int | None = None
    visual_cache_transition: Mapping[str, Any] | None = None

    @property
    def invalidates_visual_observations(self) -> bool:
        """Whether already collected director frames belong to an old cue.

        Applying a prepared prompt (including an anchor-backed node change)
        starts a new visual evidence epoch.  KV memory compaction alone only
        affects future generation; it does not alter the JPEGs that an
        in-flight director call is already judging.
        """

        return self.prompt_key is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "code": self.code,
            "reason": self.reason,
            "source_node_id": self.source_node_id,
            "target_node_id": self.target_node_id,
            "edge_id": self.edge_id,
            "transition_mode": self.transition_mode,
            "applied_before_chunk": self.applied_before_chunk,
            "intent": self.intent,
            "lead_in_stage": self.lead_in_stage,
            "prompt_key": self.prompt_key,
            "lead_in_elapsed_seconds": self.lead_in_elapsed_seconds,
            "lead_in_effective_seconds": self.lead_in_effective_seconds,
            "recent_visual_chunks": self.recent_visual_chunks,
            "visual_cache_transition": (
                dict(self.visual_cache_transition)
                if self.visual_cache_transition is not None else None
            ),
        }


@dataclass(frozen=True)
class ActiveLeadIn:
    edge_id: str
    stage_index: int
    started_chunk: int
    last_stage_chunk: int
    started_monotonic: float
    idle_baseline_seconds: float = 0.0
    last_effective_seconds: float = 0.0
    memory_pressure_level: int = 0
    last_memory_pressure_chunk: int | None = None


@dataclass(frozen=True)
class _ActivePassage:
    """An accepted commit waiting out its passage before the cut."""

    proposal: EventProposal
    source: str
    plan: TransitionPlan
    due_chunk: int


@dataclass(frozen=True)
class _QueuedProposal:
    proposal: EventProposal
    observed_context: DirectorContext | None = None


def _cached_chunks(session: Any) -> int | None:
    """Complete chunks in the session's bounded visual cache, when the
    session exposes its KV state (single-GPU plan path)."""
    state = getattr(session, "kv_state", None)
    chunk_size = getattr(session, "chunk_size", None)
    frame_seqlen = getattr(session, "frame_seqlen", None)
    if state is None or not chunk_size or not frame_seqlen:
        return None
    return int(state[1]) // (int(chunk_size) * int(frame_seqlen))


class StoryController:
    """Owns story state; generation-boundary methods mutate it.

    ``submit`` is safe from an async VLM/API thread. ``bind_session`` and
    the apply/advance methods must run on the single LingBot generation thread.
    """

    def __init__(
        self,
        graph: StoryGraph,
        *,
        initial_variables: Mapping[str, Any] | None = None,
        max_pending: int = 8,
        max_proposal_age_chunks: int = 8,
        sink_reanchor: bool = True,
        reanchor_lead_in: bool = False,
        prompt_keep_recent_chunks: int = 3,
        lead_in_pressure_interval_chunks: int = 4,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        if max_proposal_age_chunks < 0:
            raise ValueError("max_proposal_age_chunks must be non-negative")
        if prompt_keep_recent_chunks <= 0:
            raise ValueError("prompt_keep_recent_chunks must be positive")
        if lead_in_pressure_interval_chunks <= 0:
            raise ValueError("lead_in_pressure_interval_chunks must be positive")
        self.engine = StoryEngine(graph, initial_variables=initial_variables)
        self._pending: queue.Queue[_QueuedProposal] = queue.Queue(maxsize=max_pending)
        self._pending_lock = threading.RLock()
        self._max_proposal_age_chunks = max_proposal_age_chunks
        self._prepared_prompts: dict[str, Any] = {}
        self._prepared_anchors: dict[Path, Any] = {}
        self._bound = False
        self._status_lock = threading.RLock()
        self._last_result: ControlResult | None = None
        self._sink_reanchor = sink_reanchor
        self._reanchor_lead_in = reanchor_lead_in
        self._prompt_keep_recent_chunks = prompt_keep_recent_chunks
        self._lead_in_pressure_interval_chunks = lead_in_pressure_interval_chunks
        self._sink_reanchor_due: int | None = None
        self._scene_settling = False
        self._active_lead_in: ActiveLeadIn | None = None
        self._passage: _ActivePassage | None = None
        # A node id alone does not identify visual context: stage and timeout
        # change conditioning without moving the node. Fence delayed decisions
        # at those boundaries, even when their ordinary age limit still passes.
        self._evidence_floor_chunk = 0
        self._monotonic_clock = monotonic_clock

    @property
    def initial_prompt(self) -> str:
        graph = self.engine.graph
        return graph.conditioned_prompt(graph.nodes[graph.initial_node_id])

    @property
    def prepared_anchor_count(self) -> int:
        return len(self._prepared_anchors)

    @property
    def prepared_prompt_count(self) -> int:
        return len(self._prepared_prompts)

    @property
    def prepared_lead_in_prompt_count(self) -> int:
        return sum(
            len(edge.lead_in.prompts)
            for edge in self.engine.graph.edges.values()
            if edge.lead_in is not None
        )

    @staticmethod
    def lead_in_prompt_key(edge_id: str, stage_index: int) -> str:
        return f"lead_in:{edge_id}:{stage_index}"

    @staticmethod
    def passage_prompt_key(edge_id: str) -> str:
        return f"passage:{edge_id}"

    def distributed_prompt_catalog(self) -> dict[str, str]:
        """Text prompts mirrored by non-zero distributed ranks."""

        graph = self.engine.graph
        prompts = {
            node.id: graph.conditioned_prompt(node)
            for node in graph.nodes.values()
        }
        for edge in graph.edges.values():
            if edge.passage_prompt:
                prompts[self.passage_prompt_key(edge.id)] = graph.passage_prompt(edge)
            if edge.lead_in is None:
                continue
            for stage_index in range(len(edge.lead_in.prompts)):
                prompts[self.lead_in_prompt_key(edge.id, stage_index)] = (
                    graph.lead_in_prompt(edge, stage_index)
                )
        return prompts

    @classmethod
    def from_json_file(cls, path: str | Path) -> "StoryController":
        return cls(StoryGraph.from_json_file(path))

    def submit(
        self,
        raw: EventProposal | Mapping[str, Any],
        *,
        observed_context: DirectorContext | None = None,
    ) -> SubmissionResult:
        proposal = raw if isinstance(raw, EventProposal) else EventProposal.from_dict(raw)
        queued = _QueuedProposal(proposal, observed_context)
        dropped = None
        with self._pending_lock:
            try:
                self._pending.put_nowait(queued)
            except queue.Full:
                dropped = self._pending.get_nowait()
                self._pending.put_nowait(queued)
        return SubmissionResult(
            request_id=proposal.request_id,
            queued=True,
            dropped_request_id=dropped.proposal.request_id if dropped else None,
        )

    def director_context(
        self,
        *,
        chunk_id: int,
        recent_actions: tuple[str, ...] = (),
        keyframes: tuple[DirectorFrame, ...] = (),
        scene_seconds: float | None = None,
        idle_seconds: float | None = None,
        observation_epoch: int = 0,
        lead_in_recheck_min_chunks: int = 6,
        lead_in_recheck_min_keyframes: int = 2,
    ) -> DirectorContext:
        if chunk_id < 0:
            raise ValueError("chunk_id must be non-negative")
        if scene_seconds is not None and scene_seconds < 0:
            raise ValueError("scene_seconds must be non-negative")
        if idle_seconds is not None and idle_seconds < 0:
            raise ValueError("idle_seconds must be non-negative")
        if isinstance(observation_epoch, bool) or not isinstance(
            observation_epoch, int
        ):
            raise ValueError("observation_epoch must be an integer")
        if observation_epoch < 0:
            raise ValueError("observation_epoch must be non-negative")
        for value, name in (
            (lead_in_recheck_min_chunks, "lead_in_recheck_min_chunks"),
            (
                lead_in_recheck_min_keyframes,
                "lead_in_recheck_min_keyframes",
            ),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        with self._status_lock:
            snapshot = self.engine.snapshot()
            current = self.engine.graph.nodes[snapshot["current_node_id"]]
            active = self._active_lead_in
            eligible = set(self.engine.eligible_edge_ids())
            evidence_floor = self._evidence_floor_chunk
            outgoing = tuple(
                edge
                for edge in self.engine.graph.edges.values()
                if edge.id in eligible
                and (active is None or edge.id == active.edge_id)
            )
            final_stage = False
            final_stage_started_chunk = None
            final_stage_generated_chunks = 0
            fresh_keyframe_count = 0
            if active is not None:
                active_edge = self.engine.graph.edges[active.edge_id]
                assert active_edge.lead_in is not None
                final_stage = (
                    active.stage_index
                    == len(active_edge.lead_in.prompts) - 1
                )
                if final_stage:
                    final_stage_started_chunk = active.last_stage_chunk
                    fresh_keyframes = tuple(
                        frame
                        for frame in keyframes
                        if frame.chunk_id >= active.last_stage_chunk
                    )
                    fresh_keyframe_count = len(fresh_keyframes)
                    if fresh_keyframes:
                        final_stage_generated_chunks = max(
                            frame.chunk_id for frame in fresh_keyframes
                        ) - active.last_stage_chunk + 1
            lead_in_recheck = (
                final_stage
                and final_stage_generated_chunks >= lead_in_recheck_min_chunks
                and fresh_keyframe_count >= lead_in_recheck_min_keyframes
            )
        return DirectorContext(
            story_id=self.engine.graph.story_id,
            current_node_id=snapshot["current_node_id"],
            chunk_id=chunk_id,
            observation_epoch=observation_epoch,
            allowed_edge_ids=tuple(edge.id for edge in outgoing),
            state=snapshot["variables"],
            current_node_title=(
                current.metadata.get("title_ko")
                or current.metadata.get("title")
                or current.id
            ),
            current_node_prompt=current.prompt,
            current_player_goal=(
                current.metadata.get("player_goal_ko")
                or current.metadata.get("player_goal")
            ),
            scene_seconds=scene_seconds,
            idle_seconds=idle_seconds,
            recent_actions=recent_actions,
            keyframes=tuple(
                frame for frame in keyframes
                if frame.chunk_id >= evidence_floor
            ),
            allowed_edges=tuple(
                DirectorEdge(
                    id=edge.id,
                    target_node_id=edge.target,
                    event_id=edge.event_id,
                    required_observations=edge.required_observations,
                    min_confidence=edge.min_confidence,
                    trigger_type=edge.trigger_type,
                    target_title=(
                        self.engine.graph.nodes[edge.target].metadata.get("title_ko")
                        or self.engine.graph.nodes[edge.target].metadata.get("title")
                        or edge.target
                    ),
                    target_prompt=self.engine.graph.nodes[edge.target].prompt,
                    lead_in_prompts=(
                        edge.lead_in.prompts if edge.lead_in is not None else ()
                    ),
                    lead_in_min_confidence=(
                        edge.lead_in.min_confidence
                        if edge.lead_in is not None
                        else None
                    ),
                    transition_mode=edge.transition_mode.value,
                )
                for edge in outgoing
            ),
            active_lead_in_edge_id=(active.edge_id if active is not None else None),
            lead_in_stage=(active.stage_index if active is not None else None),
            lead_in_started_chunk=(
                active.started_chunk if active is not None else None
            ),
            lead_in_final_stage=final_stage,
            lead_in_final_stage_started_chunk=final_stage_started_chunk,
            lead_in_final_stage_generated_chunks=(
                final_stage_generated_chunks
            ),
            lead_in_fresh_keyframe_count=fresh_keyframe_count,
            lead_in_recheck=lead_in_recheck,
        )

    def bind_session(
        self,
        pipe: Any,
        session: Any,
        *,
        image_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        if self._bound:
            raise RuntimeError("story controller is already bound")
        if session.chunk_id != 0:
            raise RuntimeError("story controller must bind before the first chunk")
        import time as _time

        prompt_seconds = anchor_seconds = 0.0
        runtime_anchor_node_ids = set(
            self.engine.graph.runtime_anchor_node_ids()
        )
        for node in self.engine.graph.nodes.values():
            started = _time.perf_counter()
            self._prepared_prompts[node.id] = pipe.session_prepare_prompt(
                session,
                self.engine.graph.conditioned_prompt(node),
            )
            prompt_seconds += _time.perf_counter() - started
            if node.id not in runtime_anchor_node_ids:
                continue
            anchor_file = self.engine.graph.anchor_file(node)
            if anchor_file is None or anchor_file in self._prepared_anchors:
                continue
            if not anchor_file.is_file():
                raise FileNotFoundError(f"story anchor does not exist: {anchor_file}")
            if image_loader is None:
                from PIL import Image

                with Image.open(anchor_file) as image:
                    anchor_image = image.convert("RGB")
            else:
                anchor_image = image_loader(anchor_file)
            started = _time.perf_counter()
            self._prepared_anchors[anchor_file] = pipe.session_prepare_image_anchor(
                session,
                anchor_image,
            )
            anchor_seconds += _time.perf_counter() - started
        for edge in self.engine.graph.edges.values():
            if edge.passage_prompt:
                started = _time.perf_counter()
                self._prepared_prompts[self.passage_prompt_key(edge.id)] = (
                    pipe.session_prepare_prompt(
                        session, self.engine.graph.passage_prompt(edge)
                    )
                )
                prompt_seconds += _time.perf_counter() - started
            if edge.lead_in is None:
                continue
            for stage_index in range(len(edge.lead_in.prompts)):
                key = self.lead_in_prompt_key(edge.id, stage_index)
                started = _time.perf_counter()
                self._prepared_prompts[key] = pipe.session_prepare_prompt(
                    session,
                    self.engine.graph.lead_in_prompt(edge, stage_index),
                )
                prompt_seconds += _time.perf_counter() - started
        # Startup diagnostics: where per-connection story setup time goes.
        self.bind_timings = {"prompts_s": round(prompt_seconds, 2),
                             "anchors_s": round(anchor_seconds, 2)}
        self._bound = True

    def apply_next(
        self,
        pipe: Any,
        session: Any,
        *,
        idle_seconds: float | None = None,
    ) -> ControlResult | None:
        if not self._bound:
            raise RuntimeError("story controller must bind before apply_next")
        if idle_seconds is not None and idle_seconds < 0:
            raise ValueError("idle_seconds must be non-negative")
        passage = self._passage
        if passage is not None:
            # The commit was accepted on its evidence when the passage began;
            # proposals queued meanwhile stay behind it and are fenced out by
            # the scene change.
            if session.chunk_id < passage.due_chunk:
                return None
            self._passage = None
            return self._apply_ready(
                pipe, session, passage.proposal, passage.source, passage.plan
            )
        # Atomic with producer drop-oldest/append, including anchor deferral.
        # Prepared prompt/anchor operations below run after releasing this lock.
        with self._pending_lock:
            pending = self._take_next(session)
        if pending is None or isinstance(pending, ControlResult):
            return pending
        proposal, source, plan = pending
        if proposal.intent == ProposalIntent.STAGE:
            return self._apply_stage(
                pipe,
                session,
                proposal,
                source,
                idle_seconds=idle_seconds,
            )
        assert plan is not None
        if (
            plan.edge.passage_chunks
            and plan.mode == TransitionMode.ANCHOR_RESET_KV
        ):
            return self._start_passage(pipe, session, proposal, source, plan)
        return self._apply_ready(pipe, session, proposal, source, plan)

    def _start_passage(
        self, pipe: Any, session: Any, proposal: EventProposal,
        source: str, plan: TransitionPlan,
    ) -> ControlResult:
        """Play the edge's passage before cutting to the target's key image.

        The source scene's older visual memory is released so the passage
        prompt can change the picture within a few chunks; the cut discards
        that memory anyway. The story node moves when the passage ends.
        """

        edge = plan.edge
        key = self.passage_prompt_key(edge.id)
        keep_chunks = self._prompt_keep_recent_chunks
        held = _cached_chunks(session)
        if held is not None:
            keep_chunks = min(keep_chunks, held)
        visual_cache_transition = None
        if 0 < keep_chunks <= session.chunk_id:
            visual_cache_transition = pipe.session_keep_recent_visual_kv(
                session, keep_chunks=keep_chunks, keep_latent_reference=True,
            )
        pipe.session_apply_prepared_prompt(session, self._prepared_prompts[key])
        result = ControlResult(
            request_id=f"passage-{edge.id}-{session.chunk_id}",
            status="staged",
            code="passage_started",
            reason=(
                f"commit accepted; passage plays for {edge.passage_chunks} "
                "chunks before the cut"
            ),
            source_node_id=source,
            target_node_id=plan.target.id,
            edge_id=edge.id,
            transition_mode=plan.mode.value,
            applied_before_chunk=session.chunk_id,
            intent=proposal.intent.value,
            prompt_key=key,
            recent_visual_chunks=keep_chunks if visual_cache_transition else None,
            visual_cache_transition=visual_cache_transition,
        )
        with self._status_lock:
            self._passage = _ActivePassage(
                proposal, source, plan, session.chunk_id + edge.passage_chunks
            )
            self._active_lead_in = None
            self._evidence_floor_chunk = session.chunk_id
            self._last_result = result
        return result

    def _take_next(
        self, session: Any,
    ) -> tuple[EventProposal, str, TransitionPlan | None] | ControlResult | None:
        try:
            queued = self._pending.get_nowait()
        except queue.Empty:
            return None
        proposal = queued.proposal
        source = self.engine.state.current_node_id
        evidence_chunk = (
            queued.observed_context.chunk_id
            if queued.observed_context is not None
            else proposal.based_on_chunk
        )
        # The async producer's check may race a stage/timeout on this thread.
        # Validate the original observation again at the mutation boundary;
        # a host fallback's fresh based_on_chunk cannot refresh old evidence.
        if (
            queued.observed_context is not None
            and not self.is_director_context_current(queued.observed_context)
        ):
            return self._record_rejection(
                proposal.request_id,
                source,
                TransitionDecision(
                    False,
                    "stale_scene_evidence",
                    "queued director context predates the current scene or lead-in phase",
                ),
            )
        if proposal.based_on_chunk > session.chunk_id:
            return self._record_rejection(
                proposal.request_id,
                source,
                TransitionDecision(
                    False,
                    "future_evidence",
                    f"proposal is based on future chunk {proposal.based_on_chunk}",
                ),
            )
        # A host may rebase an observation-free STAGE proposal so it can be
        # applied at the next boundary, but that must not make the image/Qwen
        # context itself younger. Age and scene-phase fences use the original
        # observed chunk whenever it is available.
        age = session.chunk_id - evidence_chunk
        if age > self._max_proposal_age_chunks:
            return self._record_rejection(
                proposal.request_id,
                source,
                TransitionDecision(
                    False,
                    "stale_evidence",
                    f"proposal evidence is {age} chunks old",
                ),
            )
        if evidence_chunk < self._evidence_floor_chunk:
            return self._record_rejection(
                proposal.request_id,
                source,
                TransitionDecision(
                    False,
                    "stale_scene_evidence",
                    "proposal predates the current scene or lead-in phase "
                    f"which began at chunk {self._evidence_floor_chunk}",
                ),
            )
        if proposal.intent == ProposalIntent.STAGE:
            return proposal, source, None
        active = self._active_lead_in
        if active is not None and proposal.edge_id != active.edge_id:
            return self._record_rejection(
                proposal.request_id,
                source,
                TransitionDecision(
                    False,
                    "lead_in_edge_mismatch",
                    f"lead-in for {active.edge_id} is active; commit for "
                    f"{proposal.edge_id} is not allowed",
                ),
            )
        decision = self.engine.evaluate(proposal)
        if not decision.accepted:
            return self._record_rejection(proposal.request_id, source, decision)
        assert decision.plan is not None
        plan = decision.plan
        if plan.mode.injects_anchor and session.chunk_id == 0:
            # An image anchor is a mid-rollout condition. Keep the proposal at
            # the head of the logical stream and apply it before chunk 1.
            self._pending.put_nowait(queued)
            result = ControlResult(
                request_id=proposal.request_id,
                status="deferred",
                code="anchor_requires_history",
                reason="anchor transition deferred until after the initial chunk",
                source_node_id=source,
                target_node_id=plan.target.id,
                edge_id=plan.edge.id,
                transition_mode=plan.mode.value,
                applied_before_chunk=None,
            )
            self._set_last_result(result)
            return result
        if (
            plan.mode == TransitionMode.PROMPT_KEEP_RECENT
            and session.chunk_id < self._prompt_keep_recent_chunks
        ):
            self._pending.put_nowait(queued)
            result = ControlResult(
                request_id=proposal.request_id,
                status="deferred",
                code="continuity_requires_history",
                reason=(
                    "continuity transition deferred until enough recent visual "
                    "chunks exist"
                ),
                source_node_id=source,
                target_node_id=plan.target.id,
                edge_id=plan.edge.id,
                transition_mode=plan.mode.value,
                applied_before_chunk=None,
                recent_visual_chunks=self._prompt_keep_recent_chunks,
            )
            self._set_last_result(result)
            return result
        return proposal, source, plan

    def _apply_ready(
        self, pipe: Any, session: Any, proposal: EventProposal,
        source: str, plan: TransitionPlan,
    ) -> ControlResult:
        try:
            prompt_context = self._prepared_prompts[plan.target.id]
        except KeyError as exc:
            raise RuntimeError(
                f"prompt was not prepared for node: {plan.target.id}"
            ) from exc
        visual_cache_transition = None
        if plan.mode == TransitionMode.PROMPT_KEEP_RECENT:
            visual_cache_transition = pipe.session_keep_recent_visual_kv(
                session,
                keep_chunks=self._prompt_keep_recent_chunks,
            )
        pipe.session_apply_prepared_prompt(session, prompt_context)
        if plan.mode.injects_anchor:
            assert plan.anchor_file is not None
            condition = self._prepared_anchors.get(plan.anchor_file)
            if condition is None:
                raise RuntimeError(f"anchor was not prepared: {plan.anchor_file}")
            pipe.session_queue_image_anchor(
                session,
                condition,
                reset_visual_kv=(plan.mode == TransitionMode.ANCHOR_RESET_KV),
            )
        self._schedule_sink_reanchor(pipe, session, plan.mode)
        result = ControlResult(
            request_id=proposal.request_id,
            status="applied",
            code="accepted",
            reason="transition applied at chunk boundary",
            source_node_id=source,
            target_node_id=plan.target.id,
            edge_id=plan.edge.id,
            transition_mode=plan.mode.value,
            applied_before_chunk=session.chunk_id,
            intent=proposal.intent.value,
            prompt_key=plan.target.id,
            recent_visual_chunks=(
                self._prompt_keep_recent_chunks
                if plan.mode == TransitionMode.PROMPT_KEEP_RECENT else None
            ),
            visual_cache_transition=visual_cache_transition,
        )
        with self._status_lock:
            self.engine.commit(plan)
            self._active_lead_in = None
            self._evidence_floor_chunk = session.chunk_id
            self._last_result = result
        return result

    def _apply_stage(
        self,
        pipe: Any,
        session: Any,
        proposal: EventProposal,
        source: str,
        *,
        idle_seconds: float | None,
    ) -> ControlResult:
        decision = self.engine.evaluate_stage(proposal)
        if not decision.accepted:
            return self._record_rejection(proposal.request_id, source, decision)
        assert decision.plan is not None
        edge = decision.plan.edge
        active = self._active_lead_in
        if active is not None:
            code = (
                "lead_in_already_active"
                if active.edge_id == edge.id
                else "lead_in_conflict"
            )
            reason = (
                f"lead-in for {edge.id} is already active"
                if active.edge_id == edge.id
                else f"lead-in for {active.edge_id} is already active"
            )
            result = ControlResult(
                request_id=proposal.request_id,
                status="held",
                code=code,
                reason=reason,
                source_node_id=source,
                target_node_id=edge.target,
                edge_id=edge.id,
                intent=proposal.intent.value,
                lead_in_stage=active.stage_index,
            )
            self._set_last_result(result)
            return result
        key = self.lead_in_prompt_key(edge.id, 0)
        self._apply_lead_in_prompt(pipe, session, key)
        active = ActiveLeadIn(
            edge_id=edge.id,
            stage_index=0,
            started_chunk=session.chunk_id,
            last_stage_chunk=session.chunk_id,
            started_monotonic=self._monotonic_clock(),
            idle_baseline_seconds=max(0.0, idle_seconds or 0.0),
        )
        result = ControlResult(
            request_id=proposal.request_id,
            status="staged",
            code="lead_in_started",
            reason="first lead-in prompt applied; story node is unchanged",
            source_node_id=source,
            target_node_id=edge.target,
            edge_id=edge.id,
            applied_before_chunk=session.chunk_id,
            intent=proposal.intent.value,
            lead_in_stage=0,
            prompt_key=key,
        )
        with self._status_lock:
            self._active_lead_in = active
            self._evidence_floor_chunk = session.chunk_id
            self._last_result = result
        return result

    def maybe_advance_lead_in(
        self,
        pipe: Any,
        session: Any,
        *,
        idle_seconds: float | None = None,
    ) -> ControlResult | None:
        """Escalate or expire an armed cue at a generation boundary.

        New graphs use absolute wall-clock stage thresholds. This makes cue
        pacing independent of ``chunk_size`` and per-chunk inference latency.
        The old chunk counters remain an exact fallback for stored graphs that
        do not yet author ``stage_after_seconds``.
        """

        if not self._bound or self._active_lead_in is None:
            return None
        if idle_seconds is not None and idle_seconds < 0:
            raise ValueError("idle_seconds must be non-negative")
        active = self._active_lead_in
        edge = self.engine.graph.edges[active.edge_id]
        assert edge.lead_in is not None
        if edge.lead_in.stage_after_seconds:
            return self._advance_wall_clock_lead_in(
                pipe,
                session,
                active,
                idle_seconds=idle_seconds,
            )
        elapsed = session.chunk_id - active.started_chunk
        if elapsed >= edge.lead_in.timeout_chunks:
            source_key = edge.source
            self._apply_lead_in_prompt(pipe, session, source_key)
            result = ControlResult(
                request_id=f"lead-in-timeout-{edge.id}-{session.chunk_id}",
                status="expired",
                code="lead_in_timeout",
                reason=(
                    f"lead-in cue was not confirmed within "
                    f"{edge.lead_in.timeout_chunks} chunks; source prompt restored"
                ),
                source_node_id=edge.source,
                target_node_id=edge.target,
                edge_id=edge.id,
                applied_before_chunk=session.chunk_id,
                intent=ProposalIntent.STAGE.value,
                lead_in_stage=active.stage_index,
                prompt_key=source_key,
            )
            with self._status_lock:
                self._active_lead_in = None
                self._evidence_floor_chunk = session.chunk_id
                self._last_result = result
            return result
        next_stage = active.stage_index + 1
        if next_stage >= len(edge.lead_in.prompts):
            return self._maybe_apply_lead_in_memory_pressure(
                pipe,
                session,
                active,
                elapsed_seconds=None,
                effective_seconds=None,
                idle_baseline_seconds=active.idle_baseline_seconds,
            )
        if session.chunk_id - active.last_stage_chunk < edge.lead_in.stage_interval_chunks:
            return None
        key = self.lead_in_prompt_key(edge.id, next_stage)
        self._apply_lead_in_prompt(pipe, session, key)
        result = ControlResult(
            request_id=f"lead-in-stage-{edge.id}-{session.chunk_id}",
            status="staged",
            code="lead_in_advanced",
            reason="stronger lead-in prompt applied; story node is unchanged",
            source_node_id=edge.source,
            target_node_id=edge.target,
            edge_id=edge.id,
            applied_before_chunk=session.chunk_id,
            intent=ProposalIntent.STAGE.value,
            lead_in_stage=next_stage,
            prompt_key=key,
        )
        with self._status_lock:
            self._active_lead_in = ActiveLeadIn(
                edge_id=edge.id,
                stage_index=next_stage,
                started_chunk=active.started_chunk,
                last_stage_chunk=session.chunk_id,
                started_monotonic=active.started_monotonic,
                idle_baseline_seconds=active.idle_baseline_seconds,
                last_effective_seconds=active.last_effective_seconds,
            )
            self._last_result = result
        return result

    def _advance_wall_clock_lead_in(
        self,
        pipe: Any,
        session: Any,
        active: ActiveLeadIn,
        *,
        idle_seconds: float | None,
    ) -> ControlResult | None:
        edge = self.engine.graph.edges[active.edge_id]
        spec = edge.lead_in
        assert spec is not None
        elapsed_seconds = max(
            0.0,
            self._monotonic_clock() - active.started_monotonic,
        )
        effective_seconds = elapsed_seconds
        idle_baseline_seconds = active.idle_baseline_seconds
        if spec.idle_acceleration is not None and idle_seconds is not None:
            # user_idle_seconds resets to zero on real input. Once that happens
            # the new idle episode starts at zero instead of waiting to exceed
            # the pre-lead-in baseline from the previous episode.
            if idle_seconds < idle_baseline_seconds:
                idle_baseline_seconds = 0.0
            lead_in_idle_seconds = max(
                0.0,
                idle_seconds - idle_baseline_seconds,
            )
            accelerated_idle = max(
                0.0,
                lead_in_idle_seconds - spec.idle_acceleration.after_seconds,
            )
            effective_seconds += accelerated_idle * (
                spec.idle_acceleration.multiplier - 1.0
            )
        # A safety timeout is always real wall time. User idleness may strengthen
        # a cue but must never fabricate a timeout or commit.
        if (
            spec.timeout_seconds is not None
            and elapsed_seconds >= spec.timeout_seconds
        ):
            return self._expire_wall_clock_lead_in(
                pipe,
                session,
                active,
                elapsed_seconds=elapsed_seconds,
                effective_seconds=effective_seconds,
            )
        desired_stage = max(
            index
            for index, threshold in enumerate(spec.stage_after_seconds)
            if effective_seconds >= threshold
        )
        # Never apply two stages before the world model has generated at least
        # one complete chunk under the current prompt. A large idle jump can
        # make later stages due, but each boundary advances at most one stage.
        if (
            desired_stage <= active.stage_index
            or session.chunk_id <= active.last_stage_chunk
        ):
            pressure = self._maybe_apply_lead_in_memory_pressure(
                pipe,
                session,
                active,
                elapsed_seconds=elapsed_seconds,
                effective_seconds=effective_seconds,
                idle_baseline_seconds=idle_baseline_seconds,
            )
            if pressure is not None:
                return pressure
            if (
                effective_seconds > active.last_effective_seconds
                or idle_baseline_seconds != active.idle_baseline_seconds
            ):
                with self._status_lock:
                    self._active_lead_in = ActiveLeadIn(
                        edge_id=active.edge_id,
                        stage_index=active.stage_index,
                        started_chunk=active.started_chunk,
                        last_stage_chunk=active.last_stage_chunk,
                        started_monotonic=active.started_monotonic,
                        idle_baseline_seconds=idle_baseline_seconds,
                        last_effective_seconds=effective_seconds,
                        memory_pressure_level=active.memory_pressure_level,
                        last_memory_pressure_chunk=(
                            active.last_memory_pressure_chunk
                        ),
                    )
            return None
        next_stage = active.stage_index + 1
        key = self.lead_in_prompt_key(edge.id, next_stage)
        self._apply_lead_in_prompt(pipe, session, key)
        result = ControlResult(
            request_id=f"lead-in-stage-{edge.id}-{session.chunk_id}",
            status="staged",
            code="lead_in_advanced",
            reason=(
                "next lead-in prompt applied from wall-clock schedule after "
                "one generated-chunk minimum dwell"
            ),
            source_node_id=edge.source,
            target_node_id=edge.target,
            edge_id=edge.id,
            applied_before_chunk=session.chunk_id,
            intent=ProposalIntent.STAGE.value,
            lead_in_stage=next_stage,
            prompt_key=key,
            lead_in_elapsed_seconds=elapsed_seconds,
            lead_in_effective_seconds=effective_seconds,
        )
        with self._status_lock:
            self._active_lead_in = ActiveLeadIn(
                edge_id=edge.id,
                stage_index=next_stage,
                started_chunk=active.started_chunk,
                last_stage_chunk=session.chunk_id,
                started_monotonic=active.started_monotonic,
                idle_baseline_seconds=idle_baseline_seconds,
                last_effective_seconds=effective_seconds,
            )
            self._last_result = result
        return result

    def _maybe_apply_lead_in_memory_pressure(
        self,
        pipe: Any,
        session: Any,
        active: ActiveLeadIn,
        *,
        elapsed_seconds: float | None,
        effective_seconds: float | None,
        idle_baseline_seconds: float,
    ) -> ControlResult | None:
        """Gradually release stale source memory after the final lead-in.

        A prompt-only lead-in can deadlock: the old visual window prevents the
        authored cue from appearing, while the visual director correctly
        refuses to commit until it appears.  For continuity edges with no
        rollback timeout, progressively compact 6-ish local chunks to
        ``commit_keep + 2``, ``+ 1``, then ``commit_keep``.  No destination
        image is injected and the story node is unchanged; Qwen must still
        observe the authored cue before a commit is accepted.

        Edges that reset visual memory at commit (``anchor_reset_kv``) get the
        same pressure: their cue must also emerge from the source scene, and
        the commit discards the compacted memory anyway.
        """

        edge = self.engine.graph.edges[active.edge_id]
        spec = edge.lead_in
        assert spec is not None
        if (
            edge.transition_mode not in (TransitionMode.PROMPT_KEEP_RECENT,
                                         TransitionMode.ANCHOR_RESET_KV)
            or not spec.stage_after_seconds
            or spec.timeout_seconds is not None
            or active.stage_index != len(spec.prompts) - 1
            or active.memory_pressure_level >= 3
        ):
            return None
        next_level = active.memory_pressure_level + 1
        due_chunk = (
            active.last_stage_chunk
            + self._lead_in_pressure_interval_chunks * next_level
        )
        if session.chunk_id < due_chunk:
            return None
        keep_chunks = self._prompt_keep_recent_chunks + (3 - next_level)
        # The bounded cache may hold fewer complete chunks than that (18
        # latent frames are 4.5 chunks of 4): keep what is there instead of
        # asking the pipeline for more than it has, which ends the session.
        held = _cached_chunks(session)
        if held is not None:
            keep_chunks = min(keep_chunks, held)
        if keep_chunks <= 0 or session.chunk_id < keep_chunks:
            return None
        visual_cache_transition = pipe.session_keep_recent_visual_kv(
            session,
            keep_chunks=keep_chunks,
            # Same scene: the latent guard keeps its reference.
            keep_latent_reference=True,
        )
        result = ControlResult(
            request_id=(
                f"lead-in-memory-pressure-{edge.id}-{session.chunk_id}"
            ),
            status="staged",
            code="lead_in_memory_pressure",
            reason=(
                "final lead-in cue is still unconfirmed; progressively "
                "released older visual memory without committing the edge"
            ),
            source_node_id=edge.source,
            target_node_id=edge.target,
            edge_id=edge.id,
            transition_mode=edge.transition_mode.value,
            applied_before_chunk=session.chunk_id,
            intent=ProposalIntent.STAGE.value,
            lead_in_stage=active.stage_index,
            lead_in_elapsed_seconds=elapsed_seconds,
            lead_in_effective_seconds=effective_seconds,
            recent_visual_chunks=keep_chunks,
            visual_cache_transition=visual_cache_transition,
        )
        with self._status_lock:
            self._active_lead_in = ActiveLeadIn(
                edge_id=active.edge_id,
                stage_index=active.stage_index,
                started_chunk=active.started_chunk,
                last_stage_chunk=active.last_stage_chunk,
                started_monotonic=active.started_monotonic,
                idle_baseline_seconds=idle_baseline_seconds,
                last_effective_seconds=(
                    effective_seconds
                    if effective_seconds is not None
                    else active.last_effective_seconds
                ),
                memory_pressure_level=next_level,
                last_memory_pressure_chunk=session.chunk_id,
            )
            self._last_result = result
        return result

    def _expire_wall_clock_lead_in(
        self,
        pipe: Any,
        session: Any,
        active: ActiveLeadIn,
        *,
        elapsed_seconds: float,
        effective_seconds: float,
    ) -> ControlResult:
        edge = self.engine.graph.edges[active.edge_id]
        assert edge.lead_in is not None
        source_key = edge.source
        self._apply_lead_in_prompt(pipe, session, source_key)
        result = ControlResult(
            request_id=f"lead-in-timeout-{edge.id}-{session.chunk_id}",
            status="expired",
            code="lead_in_timeout",
            reason=(
                f"lead-in cue was not confirmed within "
                f"{edge.lead_in.timeout_seconds:g} seconds; source prompt restored"
            ),
            source_node_id=edge.source,
            target_node_id=edge.target,
            edge_id=edge.id,
            applied_before_chunk=session.chunk_id,
            intent=ProposalIntent.STAGE.value,
            lead_in_stage=active.stage_index,
            prompt_key=source_key,
            lead_in_elapsed_seconds=elapsed_seconds,
            lead_in_effective_seconds=effective_seconds,
        )
        with self._status_lock:
            self._active_lead_in = None
            self._last_result = result
        return result

    def _apply_lead_in_prompt(
        self,
        pipe: Any,
        session: Any,
        prompt_key: str,
    ) -> None:
        """Apply a cue/restored prompt and optionally refresh visual sink K/V."""

        pipe.session_apply_prepared_prompt(
            session,
            self._prepared_prompts[prompt_key],
        )
        if self._reanchor_lead_in:
            self._schedule_sink_reanchor(
                pipe,
                session,
                TransitionMode.PROMPT_ONLY,
            )

    def _schedule_sink_reanchor(
        self,
        pipe: Any,
        session: Any,
        mode: TransitionMode,
    ) -> None:
        if not self._sink_reanchor:
            self._scene_settling = False
            return
        if mode == TransitionMode.ANCHOR_RESET_KV:
            # The KV reset restarts cache writes at slot 0, so the sink is
            # refilled with the destination scene by generation itself.
            self._sink_reanchor_due = None
            self._scene_settling = False
            return
        sink_size = int(getattr(pipe, "sink_size", 0) or 0)
        if sink_size <= 0:
            self._scene_settling = False
            return
        chunk_size = int(getattr(session, "chunk_size", 1) or 1)
        fill_chunks = max(1, math.ceil(sink_size / chunk_size))
        if mode == TransitionMode.PROMPT_KEEP_RECENT:
            # A continuity commit changes the prompt while deliberately
            # retaining recent source-scene K/V. Re-anchoring as soon as the
            # sink merely has enough tokens (two chunks in the live profile)
            # pins an unfinished hybrid into the sink and can preserve sky,
            # water, or architecture for the rest of the rollout. Let one
            # complete local-attention window evolve under the destination
            # prompt before copying its newest sink-sized tail.
            local_attn_size = int(getattr(pipe, "local_attn_size", 0) or 0)
            if local_attn_size > 0:
                fill_chunks = max(
                    fill_chunks,
                    math.ceil(local_attn_size / chunk_size),
                )
            self._scene_settling = True
        else:
            self._scene_settling = False
        self._sink_reanchor_due = session.chunk_id + fill_chunks

    def maybe_reanchor_sink(self, pipe: Any, session: Any) -> dict[str, Any] | None:
        """Refresh pinned sink K/V once the new scene has enough history.

        Must run on the generation thread at a chunk boundary, like
        ``apply_next``. Returns the pipeline's log dict when the re-anchor
        ran, else None. A due re-anchor that the pipeline reports as not yet
        possible stays scheduled and is retried at the next boundary.
        """
        if not self._bound or self._sink_reanchor_due is None:
            return None
        if session.chunk_id < self._sink_reanchor_due:
            return None
        info = pipe.session_reanchor_sink(session)
        if info is None:
            return None
        self._sink_reanchor_due = None
        self._scene_settling = False
        info = dict(info)
        info["chunk_id"] = session.chunk_id
        info["node_id"] = self.engine.state.current_node_id
        return info

    def _record_rejection(
        self,
        request_id: str,
        source: str,
        decision: TransitionDecision,
    ) -> ControlResult:
        result = ControlResult(
            request_id=request_id,
            status="rejected",
            code=decision.code,
            reason=decision.reason,
            source_node_id=source,
        )
        self._set_last_result(result)
        return result

    def _set_last_result(self, result: ControlResult) -> None:
        with self._status_lock:
            self._last_result = result

    def is_director_context_current(self, context: DirectorContext) -> bool:
        """Check async results before converting no_event to a host fallback."""

        with self._status_lock:
            return (
                context.story_id == self.engine.graph.story_id
                and context.current_node_id == self.engine.state.current_node_id
                and context.chunk_id >= self._evidence_floor_chunk
            )

    def status(self) -> dict[str, Any]:
        with self._status_lock:
            last = self._last_result.to_dict() if self._last_result else None
            snapshot = self.engine.snapshot()
            current = self.engine.graph.nodes[snapshot["current_node_id"]]
            allowed_edges = [
                edge
                for edge in self.engine.graph.edges.values()
                if edge.source == snapshot["current_node_id"]
            ]
            active = self._active_lead_in
        return {
            **snapshot,
            "current_node": {
                "id": current.id,
                "metadata": dict(current.metadata),
            },
            "allowed_edges": [
                {
                    "id": edge.id,
                    "target_node_id": edge.target,
                    "target_title": self.engine.graph.nodes[
                        edge.target
                    ].metadata.get("title"),
                    "target_title_ko": self.engine.graph.nodes[
                        edge.target
                    ].metadata.get("title_ko"),
                    "trigger_type": edge.trigger_type,
                    "required_state": dict(edge.required_state),
                    "has_lead_in": edge.lead_in is not None,
                }
                for edge in allowed_edges
            ],
            "pending_proposals": self._pending.qsize(),
            "last_control_result": last,
            "session_bound": self._bound,
            "scene_settling": self._scene_settling,
            "sink_reanchor_due_chunk": self._sink_reanchor_due,
            "lead_in": (
                {
                    "edge_id": active.edge_id,
                    "stage": active.stage_index,
                    "started_chunk": active.started_chunk,
                    "last_stage_chunk": active.last_stage_chunk,
                    "idle_baseline_seconds": active.idle_baseline_seconds,
                    "timing_mode": (
                        "wall_clock"
                        if self.engine.graph.edges[
                            active.edge_id
                        ].lead_in.stage_after_seconds
                        else "legacy_chunks"
                    ),
                    "elapsed_seconds": max(
                        0.0,
                        self._monotonic_clock() - active.started_monotonic,
                    ),
                    "effective_seconds": active.last_effective_seconds,
                    "memory_pressure_level": active.memory_pressure_level,
                    "last_memory_pressure_chunk": (
                        active.last_memory_pressure_chunk
                    ),
                }
                if active is not None
                else None
            ),
        }
