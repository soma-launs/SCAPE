"""Deterministic navigation guards that may reveal authored story cues."""

from __future__ import annotations

from .contracts import EventProposal, ProposalIntent, StoryGraph


def forward_reveal_threshold(
    graph: StoryGraph,
    current_node_id: str,
) -> int | None:
    node = graph.nodes[current_node_id]
    edge_id = node.metadata.get("forward_reveal_edge_id")
    if edge_id is None:
        return None
    threshold = node.metadata.get("forward_reveal_chunks")
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise ValueError(
            f"node {node.id} forward_reveal_chunks must be an integer"
        )
    if threshold <= 0:
        raise ValueError(
            f"node {node.id} forward_reveal_chunks must be positive"
        )
    edge = graph.edges.get(edge_id)
    if edge is None or edge.source != node.id:
        raise ValueError(
            f"node {node.id} forward_reveal_edge_id is not an outgoing edge"
        )
    return threshold


def build_forward_reveal_proposal(
    graph: StoryGraph,
    *,
    current_node_id: str,
    consecutive_forward_chunks: int,
    based_on_chunk: int,
) -> EventProposal | None:
    """Return the authored cue edge only after its movement guard passes."""

    threshold = forward_reveal_threshold(graph, current_node_id)
    if threshold is None or consecutive_forward_chunks < threshold:
        return None
    node = graph.nodes[current_node_id]
    edge_id = node.metadata["forward_reveal_edge_id"]
    edge = graph.edges[edge_id]
    observation = node.metadata.get(
        "forward_reveal_observation",
        "forward_progress_reached",
    )
    if not isinstance(observation, str) or not observation:
        raise ValueError(
            f"node {node.id} forward_reveal_observation must be a string"
        )
    return EventProposal(
        request_id=f"navigation-forward-{current_node_id}-{based_on_chunk}",
        current_node_id=current_node_id,
        edge_id=edge.id,
        event_id=edge.event_id,
        confidence=1.0,
        # Movement can request the authored cue; it cannot assert that a
        # future visual cue has already appeared or commit its target node.
        intent=(ProposalIntent.STAGE if edge.lead_in is not None else ProposalIntent.COMMIT),
        observations=(() if edge.lead_in is not None else (observation,)),
        evidence=(
            f"forward input held for {consecutive_forward_chunks} chunks",
        ),
        based_on_chunk=based_on_chunk,
    )
