"""Policy for combining a live VLM decision with an idle-time escape hatch."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .contracts import DirectorContext, EventProposal, ProposalIntent


@dataclass(frozen=True)
class LiveDirectorDecision:
    """One host-owned resolution of a Qwen observation."""

    proposal: EventProposal | None
    source: str
    reason: str
    idle_seconds: float


def resolve_live_director_decision(
    context: DirectorContext,
    qwen_proposal: EventProposal | None,
    *,
    idle_seconds: float,
    idle_advance_seconds: float = 5.0,
    scene_seconds: float | None = None,
    minimum_scene_seconds: float = 0.0,
    linear_advance_seconds: float = 12.0,
    allow_linear_anchor_timeout: bool = False,
    idle_request_id: str | None = None,
    idle_based_on_chunk: int | None = None,
) -> LiveDirectorDecision:
    """Prefer Qwen, then stage or advance a linear story after a timeout.

    The fallback is intentionally narrow. It only runs after Qwen returns
    ``no_event`` and only when the current node has exactly one eligible edge.
    It can be reached by genuine user idle or by the maximum scene dwell time,
    preventing continuous input from deadlocking a linear rollout. Provider
    errors are handled by the caller and must not enter this function as a
    synthetic ``no_event``.
    """

    if idle_seconds < 0:
        raise ValueError("idle_seconds must be non-negative")
    if idle_advance_seconds <= 0:
        raise ValueError("idle_advance_seconds must be positive")
    if scene_seconds is not None and scene_seconds < 0:
        raise ValueError("scene_seconds must be non-negative")
    if minimum_scene_seconds < 0:
        raise ValueError("minimum_scene_seconds must be non-negative")
    if linear_advance_seconds <= 0:
        raise ValueError("linear_advance_seconds must be positive")
    if idle_based_on_chunk is not None:
        if idle_based_on_chunk < context.chunk_id:
            raise ValueError(
                "idle_based_on_chunk cannot precede the observed context chunk"
            )

    minimum_reached = (
        scene_seconds is None or scene_seconds >= minimum_scene_seconds
    )
    idle_reached = idle_seconds >= idle_advance_seconds
    scene_reached = (
        scene_seconds is not None
        and scene_seconds >= linear_advance_seconds
    )
    if (
        minimum_reached
        and allow_linear_anchor_timeout
        and scene_reached
        and context.active_lead_in_edge_id is not None
        and len(context.allowed_edges) == 1
        and (
            qwen_proposal is None
            or qwen_proposal.intent != ProposalIntent.COMMIT
        )
    ):
        edge = context.allowed_edges[0]
        based_on_chunk = (
            context.chunk_id
            if idle_based_on_chunk is None
            else idle_based_on_chunk
        )
        continuity_transition = (
            edge.transition_mode == "prompt_keep_recent"
        )
        proposal = EventProposal(
            request_id=(
                idle_request_id
                or f"scene-anchor-timeout-{context.current_node_id}-"
                f"{based_on_chunk}"
            ),
            current_node_id=context.current_node_id,
            edge_id=edge.id,
            event_id=edge.event_id,
            confidence=1.0,
            observations=edge.required_observations,
            evidence=(
                "host linear-scene deadline selected the only authored edge "
                f"after {scene_seconds:.3f} seconds",
                (
                    "Qwen did not confirm the lead-in cue before the deadline; "
                    "the host will preserve recent visual memory and continue "
                    "under the destination prompt"
                    if continuity_transition else
                    "Qwen did not confirm the lead-in cue before the deadline; "
                    "the target anchor will provide the scene boundary"
                ),
            ),
            based_on_chunk=based_on_chunk,
            intent=ProposalIntent.COMMIT,
        )
        return LiveDirectorDecision(
            proposal=proposal,
            source=(
                "scene_continuity_timeout"
                if continuity_transition else "scene_anchor_timeout"
            ),
            reason=(
                (
                    "active lead-in missed its visual deadline; committed the "
                    "only authored edge with recent visual continuity"
                    if continuity_transition else
                    "active lead-in missed its visual deadline; committed the "
                    "only authored edge so its node anchor can reset the scene"
                )
            ),
            idle_seconds=idle_seconds,
        )
    if qwen_proposal is not None and minimum_reached:
        # A stage proposal changes only host-authored prompt conditioning; it
        # deliberately carries no visual observations.  Bedrock latency can
        # otherwise make this harmless route-selection decision 9-12 chunks
        # old before the generation loop consumes it.  Rebase only STAGE to
        # the latest host-owned chunk.  COMMIT remains pinned to the observed
        # frame because visual evidence must never be made artificially fresh.
        if qwen_proposal.intent == ProposalIntent.STAGE:
            active_edge_id = context.active_lead_in_edge_id
            if active_edge_id is not None:
                relationship = (
                    "already active"
                    if qwen_proposal.edge_id == active_edge_id
                    else f"conflicts with active lead-in {active_edge_id}"
                )
                return LiveDirectorDecision(
                    proposal=None,
                    source="qwen_redundant_stage",
                    reason=(
                        f"Qwen stage for {qwen_proposal.edge_id} is {relationship}; "
                        "wait for fresh visual evidence instead of restaging"
                    ),
                    idle_seconds=idle_seconds,
                )
            latest_chunk = (
                qwen_proposal.based_on_chunk
                if idle_based_on_chunk is None
                else idle_based_on_chunk
            )
            if latest_chunk > qwen_proposal.based_on_chunk:
                qwen_proposal = replace(
                    qwen_proposal,
                    based_on_chunk=latest_chunk,
                )
                reason = (
                    "Qwen proposed an authored lead-in; host rebased its "
                    "observation-free stage to the latest completed chunk"
                )
            else:
                reason = "Qwen proposed an authored edge"
        else:
            reason = "Qwen proposed an authored edge"
        return LiveDirectorDecision(
            proposal=qwen_proposal,
            source="qwen",
            reason=reason,
            idle_seconds=idle_seconds,
        )

    if not minimum_reached:
        return LiveDirectorDecision(
            proposal=None,
            source="minimum_scene_dwell",
            reason=(
                f"scene {scene_seconds:.3f}s is below the minimum dwell "
                f"{minimum_scene_seconds:.3f}s; transition held"
            ),
            idle_seconds=idle_seconds,
        )

    if not idle_reached and not scene_reached:
        return LiveDirectorDecision(
            proposal=None,
            source="qwen_no_event",
            reason=(
                f"Qwen returned no_event; idle {idle_seconds:.3f}s is below "
                f"{idle_advance_seconds:.3f}s and scene "
                f"{(scene_seconds or 0.0):.3f}s is below "
                f"{linear_advance_seconds:.3f}s"
            ),
            idle_seconds=idle_seconds,
        )

    if context.active_lead_in_edge_id is not None:
        return LiveDirectorDecision(
            proposal=None,
            source="lead_in_waiting_for_cue",
            reason=(
                f"lead-in for {context.active_lead_in_edge_id} is active; "
                "host timeout cannot fabricate visual confirmation"
            ),
            idle_seconds=idle_seconds,
        )

    if len(context.allowed_edges) != 1:
        return LiveDirectorDecision(
            proposal=None,
            source="idle_ambiguous",
            reason=(
                "timeout fallback requires exactly one authored outgoing edge; "
                f"found {len(context.allowed_edges)}"
            ),
            idle_seconds=idle_seconds,
        )

    edge = context.allowed_edges[0]
    if not edge.lead_in_prompts and (
        edge.trigger_type != "automatic" or edge.required_observations
    ):
        return LiveDirectorDecision(
            proposal=None,
            source="awaiting_authored_trigger",
            reason=(
                f"edge {edge.id} requires its authored trigger; timeout cannot "
                "supply visual observations or player actions"
            ),
            idle_seconds=idle_seconds,
        )
    intent = (
        ProposalIntent.STAGE
        if edge.lead_in_prompts
        else ProposalIntent.COMMIT
    )
    based_on_chunk = (
        context.chunk_id
        if idle_based_on_chunk is None
        else idle_based_on_chunk
    )
    timeout_source = "idle_timeout" if idle_reached else "scene_timeout"
    request_prefix = "idle-timeout" if idle_reached else "scene-timeout"
    request_id = idle_request_id or (
        f"{request_prefix}-{context.current_node_id}-{based_on_chunk}"
    )
    proposal = EventProposal(
        request_id=request_id,
        current_node_id=context.current_node_id,
        edge_id=edge.id,
        event_id=edge.event_id,
        confidence=1.0,
        observations=(),
        evidence=(
            (
                f"host idle timeout reached after {idle_seconds:.3f} seconds"
                if idle_reached
                else "host linear-scene timeout reached after "
                f"{scene_seconds:.3f} seconds"
            ),
            "Qwen returned no_event",
        ),
        based_on_chunk=based_on_chunk,
        intent=intent,
    )
    return LiveDirectorDecision(
        proposal=proposal,
        source=timeout_source,
        reason=(
            (
                "Qwen returned no_event and user was idle for "
                f"{idle_seconds:.3f}s"
                if idle_reached
                else "Qwen returned no_event and the linear scene lasted "
                f"{scene_seconds:.3f}s"
            )
        ),
        idle_seconds=idle_seconds,
    )
