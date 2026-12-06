"""Deterministic StoryGraph transition validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .contracts import EventProposal, SceneNode, StoryEdge, StoryGraph, TransitionMode


@dataclass
class StoryState:
    current_node_id: str
    variables: dict[str, Any] = field(default_factory=dict)
    revision: int = 0
    visited_node_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TransitionPlan:
    request_id: str
    edge: StoryEdge
    target: SceneNode
    mode: TransitionMode
    prompt: str
    anchor_file: Path | None


@dataclass(frozen=True)
class TransitionDecision:
    accepted: bool
    code: str
    reason: str
    plan: TransitionPlan | None = None


class StoryEngine:
    def __init__(
        self,
        graph: StoryGraph,
        *,
        initial_variables: Mapping[str, Any] | None = None,
    ) -> None:
        self.graph = graph
        self.state = StoryState(
            current_node_id=graph.initial_node_id,
            variables=dict(initial_variables or {}),
            visited_node_ids=[graph.initial_node_id],
        )

    def allowed_edge_ids(self) -> tuple[str, ...]:
        return tuple(
            edge.id
            for edge in self.graph.edges.values()
            if edge.source == self.state.current_node_id
        )

    def eligible_edge_ids(self) -> tuple[str, ...]:
        """Director choices whose state guards hold, without redefining terminal."""

        return tuple(
            edge_id
            for edge_id in self.allowed_edge_ids()
            if all(
                self.state.variables.get(key) == expected
                for key, expected in self.graph.edges[edge_id].required_state.items()
            )
        )

    def evaluate(self, proposal: EventProposal) -> TransitionDecision:
        edge, rejection = self._validate_common(proposal)
        if rejection is not None:
            return rejection
        assert edge is not None
        if proposal.confidence < edge.min_confidence:
            return TransitionDecision(
                False,
                "low_confidence",
                f"confidence {proposal.confidence:.3f} is below "
                f"{edge.min_confidence:.3f}",
            )
        missing = sorted(set(edge.required_observations) - set(proposal.observations))
        if missing:
            return TransitionDecision(
                False,
                "missing_observations",
                f"missing required observations: {', '.join(missing)}",
            )
        return self._accepted_plan(proposal, edge)

    def evaluate_stage(self, proposal: EventProposal) -> TransitionDecision:
        """Validate edge selection without pretending its visual cue exists."""

        edge, rejection = self._validate_common(proposal)
        if rejection is not None:
            return rejection
        assert edge is not None
        if edge.lead_in is None:
            return TransitionDecision(
                False,
                "lead_in_not_authored",
                f"edge {edge.id} has no authored lead_in",
            )
        if proposal.confidence < edge.lead_in.min_confidence:
            return TransitionDecision(
                False,
                "low_stage_confidence",
                f"stage confidence {proposal.confidence:.3f} is below "
                f"{edge.lead_in.min_confidence:.3f}",
            )
        return self._accepted_plan(proposal, edge)

    def _validate_common(
        self,
        proposal: EventProposal,
    ) -> tuple[StoryEdge | None, TransitionDecision | None]:
        if proposal.current_node_id != self.state.current_node_id:
            return None, TransitionDecision(
                False, "stale_node", f"proposal targets {proposal.current_node_id}, "
                f"current node is {self.state.current_node_id}"
            )
        edge = self.graph.edges.get(proposal.edge_id)
        if edge is None:
            return None, TransitionDecision(
                False, "unknown_edge", "edge is not in graph"
            )
        if edge.source != self.state.current_node_id:
            return None, TransitionDecision(
                False,
                "edge_not_allowed",
                f"edge source is {edge.source}, current node is {self.state.current_node_id}",
            )
        if edge.event_id is not None and proposal.event_id != edge.event_id:
            return None, TransitionDecision(
                False,
                "event_mismatch",
                f"edge requires event_id {edge.event_id}",
            )
        wrong_state = {
            key: {"expected": expected, "actual": self.state.variables.get(key)}
            for key, expected in edge.required_state.items()
            if self.state.variables.get(key) != expected
        }
        if wrong_state:
            return None, TransitionDecision(
                False,
                "state_guard_failed",
                f"state guard failed: {wrong_state}",
            )
        return edge, None

    def _accepted_plan(
        self,
        proposal: EventProposal,
        edge: StoryEdge,
    ) -> TransitionDecision:
        target = self.graph.nodes[edge.target]
        return TransitionDecision(
            True,
            "accepted",
            "transition guards passed",
            TransitionPlan(
                request_id=proposal.request_id,
                edge=edge,
                target=target,
                mode=edge.transition_mode,
                prompt=target.prompt,
                anchor_file=self.graph.anchor_file(target),
            ),
        )

    def commit(self, plan: TransitionPlan) -> None:
        if plan.edge.source != self.state.current_node_id:
            raise RuntimeError("cannot commit a transition from a stale source node")
        self.state.variables.update(plan.edge.state_updates)
        self.state.current_node_id = plan.target.id
        self.state.revision += 1
        self.state.visited_node_ids.append(plan.target.id)

    def snapshot(self) -> dict[str, Any]:
        return {
            "story_id": self.graph.story_id,
            "current_node_id": self.state.current_node_id,
            "revision": self.state.revision,
            "variables": dict(self.state.variables),
            "visited_node_ids": list(self.state.visited_node_ids),
            "allowed_edge_ids": list(self.allowed_edge_ids()),
        }
