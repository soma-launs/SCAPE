"""Strict, dependency-free contracts between a VLM director and LingBot.

The runtime VLM may propose a graph edge, but it cannot provide a raw prompt,
an anchor tensor, or a KV-cache operation. Those low-level controls remain in
the authored StoryGraph and are selected by the deterministic state engine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = 1


class TransitionMode(str, Enum):
    PROMPT_ONLY = "prompt_only"
    PROMPT_KEEP_RECENT = "prompt_keep_recent"
    ANCHOR_KEEP_KV = "anchor_keep_kv"
    ANCHOR_RESET_KV = "anchor_reset_kv"

    @property
    def injects_anchor(self) -> bool:
        return self in {
            TransitionMode.ANCHOR_KEEP_KV,
            TransitionMode.ANCHOR_RESET_KV,
        }


class ProposalIntent(str, Enum):
    """What the director wants to do with one authored edge."""

    STAGE = "stage"
    COMMIT = "commit"


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _optional_string(value: Any, name: str) -> str | None:
    if value is None:
        return None
    return _string(value, name)


def _string_tuple(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array of strings")
    result = tuple(_string(item, f"{name}[]") for item in value)
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def _version(data: Mapping[str, Any], name: str) -> None:
    if "schema_version" not in data:
        raise ValueError(f"{name}.schema_version is required")
    version = data["schema_version"]
    if isinstance(version, bool) or version != SCHEMA_VERSION:
        raise ValueError(
            f"{name}.schema_version must be {SCHEMA_VERSION}, got {version!r}"
        )


def _only(data: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {', '.join(unknown)}")


@dataclass(frozen=True)
class SceneNode:
    id: str
    prompt: str
    anchor_path: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Any) -> "SceneNode":
        data = _mapping(raw, "node")
        _only(data, {"id", "prompt", "anchor_path", "metadata"}, "node")
        metadata = data.get("metadata", {})
        return cls(
            id=_string(data.get("id"), "node.id"),
            prompt=_string(data.get("prompt"), "node.prompt"),
            anchor_path=_optional_string(data.get("anchor_path"), "node.anchor_path"),
            metadata=dict(_mapping(metadata, "node.metadata")),
        )


@dataclass(frozen=True)
class LeadInIdleAcceleration:
    """Increase lead-in timeline speed after sustained user inactivity."""

    after_seconds: float = 5.0
    multiplier: float = 3.0

    @classmethod
    def from_dict(cls, raw: Any) -> "LeadInIdleAcceleration":
        data = _mapping(raw, "edge.lead_in.idle_acceleration")
        _only(
            data,
            {"after_seconds", "multiplier"},
            "edge.lead_in.idle_acceleration",
        )
        after_seconds = data.get("after_seconds", 5.0)
        multiplier = data.get("multiplier", 3.0)
        for value, name in (
            (after_seconds, "edge.lead_in.idle_acceleration.after_seconds"),
            (multiplier, "edge.lead_in.idle_acceleration.multiplier"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
        after_seconds = float(after_seconds)
        multiplier = float(multiplier)
        if after_seconds < 0:
            raise ValueError(
                "edge.lead_in.idle_acceleration.after_seconds must be non-negative"
            )
        if multiplier <= 1.0:
            raise ValueError(
                "edge.lead_in.idle_acceleration.multiplier must be greater than 1"
            )
        return cls(after_seconds=after_seconds, multiplier=multiplier)


@dataclass(frozen=True)
class LeadInSpec:
    """Progressive source-scene cues that make a transition observable.

    Every prompt is a complete visual delta to mix into the source node. The
    runtime applies one stage at a time but does not move StoryState until a
    later commit proposal satisfies the edge's normal observation guards.
    """

    prompts: tuple[str, ...]
    stage_interval_chunks: int = 2
    timeout_chunks: int = 12
    min_confidence: float = 0.5
    stage_after_seconds: tuple[float, ...] = ()
    timeout_seconds: float | None = None
    idle_acceleration: LeadInIdleAcceleration | None = None

    @classmethod
    def from_dict(cls, raw: Any) -> "LeadInSpec":
        data = _mapping(raw, "edge.lead_in")
        _only(
            data,
            {
                "prompts",
                "stage_interval_chunks",
                "timeout_chunks",
                "min_confidence",
                "stage_after_seconds",
                "timeout_seconds",
                "idle_acceleration",
            },
            "edge.lead_in",
        )
        prompts = _string_tuple(data.get("prompts"), "edge.lead_in.prompts")
        if not prompts:
            raise ValueError("edge.lead_in.prompts must not be empty")
        stage_interval = data.get("stage_interval_chunks", 2)
        timeout = data.get("timeout_chunks", 12)
        for value, name in (
            (stage_interval, "edge.lead_in.stage_interval_chunks"),
            (timeout, "edge.lead_in.timeout_chunks"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        confidence = data.get("min_confidence", 0.5)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("edge.lead_in.min_confidence must be a number")
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("edge.lead_in.min_confidence must be between 0 and 1")
        raw_stage_seconds = data.get("stage_after_seconds", [])
        if not isinstance(raw_stage_seconds, list):
            raise ValueError("edge.lead_in.stage_after_seconds must be an array")
        stage_after_seconds: list[float] = []
        for index, value in enumerate(raw_stage_seconds):
            name = f"edge.lead_in.stage_after_seconds[{index}]"
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            value = float(value)
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
            stage_after_seconds.append(value)
        if stage_after_seconds:
            if len(stage_after_seconds) != len(prompts):
                raise ValueError(
                    "edge.lead_in.stage_after_seconds must have one entry per prompt"
                )
            if stage_after_seconds[0] != 0.0:
                raise ValueError(
                    "edge.lead_in.stage_after_seconds must start with 0"
                )
            if any(
                later <= earlier
                for earlier, later in zip(
                    stage_after_seconds, stage_after_seconds[1:]
                )
            ):
                raise ValueError(
                    "edge.lead_in.stage_after_seconds must be strictly increasing"
                )
        raw_timeout_seconds = data.get("timeout_seconds")
        if raw_timeout_seconds is not None:
            if isinstance(raw_timeout_seconds, bool) or not isinstance(
                raw_timeout_seconds, (int, float)
            ):
                raise ValueError(
                    "edge.lead_in.timeout_seconds must be a number or null"
                )
            timeout_seconds = float(raw_timeout_seconds)
            if timeout_seconds <= 0:
                raise ValueError("edge.lead_in.timeout_seconds must be positive")
            if stage_after_seconds and timeout_seconds <= stage_after_seconds[-1]:
                raise ValueError(
                    "edge.lead_in.timeout_seconds must be greater than the final "
                    "stage_after_seconds entry"
                )
        else:
            timeout_seconds = None
        idle_acceleration = (
            LeadInIdleAcceleration.from_dict(data["idle_acceleration"])
            if data.get("idle_acceleration") is not None
            else None
        )
        if idle_acceleration is not None and not stage_after_seconds:
            raise ValueError(
                "edge.lead_in.idle_acceleration requires stage_after_seconds"
            )
        return cls(
            prompts=prompts,
            stage_interval_chunks=stage_interval,
            timeout_chunks=timeout,
            min_confidence=confidence,
            stage_after_seconds=tuple(stage_after_seconds),
            timeout_seconds=timeout_seconds,
            idle_acceleration=idle_acceleration,
        )


@dataclass(frozen=True)
class StoryEdge:
    id: str
    source: str
    target: str
    transition_mode: TransitionMode
    event_id: str | None = None
    required_observations: tuple[str, ...] = ()
    required_state: Mapping[str, Any] = field(default_factory=dict)
    state_updates: Mapping[str, Any] = field(default_factory=dict)
    trigger_type: str = "visual_observation"
    min_confidence: float = 0.0
    lead_in: LeadInSpec | None = None
    # What the player does or sees to move on, in their words ("go through
    # the half-open door at the end of the corridor"). Shown in the player
    # UI; the director still decides from required_observations.
    hint: str | None = None
    # Shown for passage_chunks chunks between an accepted commit and the cut
    # to the target's key image: the player moving into the opening, so the
    # cut reads as going through it instead of a jump from a standing view.
    passage_prompt: str | None = None
    passage_chunks: int = 0

    @classmethod
    def from_dict(cls, raw: Any) -> "StoryEdge":
        data = _mapping(raw, "edge")
        _only(
            data,
            {
                "id",
                "source",
                "target",
                "transition_mode",
                "event_id",
                "required_observations",
                "required_state",
                "state_updates",
                "trigger_type",
                "min_confidence",
                "lead_in",
                "hint",
                "passage_prompt",
                "passage_chunks",
            },
            "edge",
        )
        passage_prompt = _optional_string(
            data.get("passage_prompt") or None, "edge.passage_prompt"
        )
        passage_chunks = data.get("passage_chunks", 0)
        if (
            isinstance(passage_chunks, bool)
            or not isinstance(passage_chunks, int)
            or not 0 <= passage_chunks <= 8
        ):
            raise ValueError("edge.passage_chunks must be an integer from 0 to 8")
        if bool(passage_prompt) != bool(passage_chunks):
            raise ValueError(
                "edge.passage_prompt and edge.passage_chunks must be set together"
            )
        try:
            mode = TransitionMode(data.get("transition_mode", "prompt_only"))
        except ValueError as exc:
            allowed = ", ".join(item.value for item in TransitionMode)
            raise ValueError(f"edge.transition_mode must be one of: {allowed}") from exc
        confidence = data.get("min_confidence", 0.0)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("edge.min_confidence must be a number")
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("edge.min_confidence must be between 0 and 1")
        required_state = dict(
            _mapping(data.get("required_state", {}), "edge.required_state")
        )
        state_updates = dict(
            _mapping(data.get("state_updates", {}), "edge.state_updates")
        )
        trigger_type = data.get("trigger_type", "visual_observation")
        allowed_trigger_types = {
            "player_action",
            "visual_observation",
            "control_instruction",
            "objective_complete",
            "automatic",
            "ending",
        }
        if trigger_type not in allowed_trigger_types:
            raise ValueError(
                "edge.trigger_type must be one of: "
                + ", ".join(sorted(allowed_trigger_types))
            )
        return cls(
            id=_string(data.get("id"), "edge.id"),
            source=_string(data.get("source"), "edge.source"),
            target=_string(data.get("target"), "edge.target"),
            transition_mode=mode,
            event_id=_optional_string(data.get("event_id"), "edge.event_id"),
            required_observations=_string_tuple(
                data.get("required_observations", []),
                "edge.required_observations",
            ),
            required_state=required_state,
            state_updates=state_updates,
            trigger_type=trigger_type,
            min_confidence=confidence,
            lead_in=(
                LeadInSpec.from_dict(data["lead_in"])
                if data.get("lead_in") is not None
                else None
            ),
            hint=_optional_string(data.get("hint") or None, "edge.hint"),
            passage_prompt=passage_prompt,
            passage_chunks=passage_chunks,
        )


@dataclass(frozen=True)
class StoryGraph:
    story_id: str
    initial_node_id: str
    nodes: Mapping[str, SceneNode]
    edges: Mapping[str, StoryEdge]
    source_dir: Path = Path(".")
    background_prompt: str = ""

    @classmethod
    def from_dict(
        cls,
        raw: Any,
        *,
        source_dir: str | Path = ".",
    ) -> "StoryGraph":
        data = _mapping(raw, "story_graph")
        _version(data, "story_graph")
        _only(
            data,
            {
                "schema_version",
                "story_id",
                "initial_node_id",
                "nodes",
                "edges",
                "background_prompt",
            },
            "story_graph",
        )
        raw_nodes = data.get("nodes")
        raw_edges = data.get("edges")
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise ValueError("story_graph.nodes must be a non-empty array")
        if not isinstance(raw_edges, list):
            raise ValueError("story_graph.edges must be an array")
        nodes_list = [SceneNode.from_dict(item) for item in raw_nodes]
        edges_list = [StoryEdge.from_dict(item) for item in raw_edges]
        nodes = {node.id: node for node in nodes_list}
        edges = {edge.id: edge for edge in edges_list}
        if len(nodes) != len(nodes_list):
            raise ValueError("story_graph contains duplicate node ids")
        if len(edges) != len(edges_list):
            raise ValueError("story_graph contains duplicate edge ids")
        initial = _string(data.get("initial_node_id"), "story_graph.initial_node_id")
        if initial not in nodes:
            raise ValueError(f"initial node does not exist: {initial}")
        for edge in edges.values():
            if edge.source not in nodes:
                raise ValueError(f"edge {edge.id} has unknown source {edge.source}")
            if edge.target not in nodes:
                raise ValueError(f"edge {edge.id} has unknown target {edge.target}")
            target = nodes[edge.target]
            if edge.transition_mode.injects_anchor and not target.anchor_path:
                raise ValueError(
                    f"edge {edge.id} uses {edge.transition_mode.value} but target "
                    f"node {target.id} has no anchor_path"
                )
        return cls(
            story_id=_string(data.get("story_id"), "story_graph.story_id"),
            initial_node_id=initial,
            nodes=nodes,
            edges=edges,
            source_dir=Path(source_dir).resolve(),
            background_prompt=(
                _optional_string(
                    data.get("background_prompt"), "story_graph.background_prompt"
                )
                or ""
            ),
        )

    def conditioned_prompt(self, node: SceneNode) -> str:
        """Node prompt with the world-identity background prefixed (a_B).

        Every prompt swap replaces 100% of the text conditioning, so world
        identity (place, era, style, first-person camera) must ride along
        with every node prompt or it silently drops out at the first
        transition. Prompts that already start with the background (e.g.
        hand-authored graphs) are passed through unchanged.
        """
        background = self.background_prompt.strip()
        prompt = node.prompt.strip()
        if not background or prompt.startswith(background):
            return prompt
        return f"{background} {prompt}"

    def lead_in_prompt(self, edge: StoryEdge, stage_index: int) -> str:
        """Return source identity plus one progressively stronger edge cue."""

        if edge.lead_in is None:
            raise ValueError(f"edge {edge.id} has no lead_in")
        try:
            cue = edge.lead_in.prompts[stage_index]
        except IndexError as exc:
            raise ValueError(
                f"edge {edge.id} has no lead_in stage {stage_index}"
            ) from exc
        source_prompt = self.conditioned_prompt(self.nodes[edge.source])
        return f"{source_prompt} {cue}"

    def passage_prompt(self, edge: StoryEdge) -> str:
        """Return source identity plus the edge's passage."""

        if not edge.passage_prompt:
            raise ValueError(f"edge {edge.id} has no passage_prompt")
        source_prompt = self.conditioned_prompt(self.nodes[edge.source])
        return f"{source_prompt} {edge.passage_prompt}"

    @classmethod
    def from_json_file(cls, path: str | Path) -> "StoryGraph":
        graph_path = Path(path).resolve()
        data = json.loads(graph_path.read_text(encoding="utf-8"))
        return cls.from_dict(data, source_dir=graph_path.parent)

    def anchor_file(self, node: SceneNode) -> Path | None:
        if node.anchor_path is None:
            return None
        path = Path(node.anchor_path)
        return path if path.is_absolute() else self.source_dir / path

    def runtime_anchor_node_ids(self) -> tuple[str, ...]:
        """Return anchors that can actually be injected during this session.

        The initial node anchor always seeds the session. Destination anchors
        are prepared only when at least one incoming edge uses an anchor
        transition mode.  Keeping authored anchors on continuity-only nodes is
        still useful for review and recovery, but encoding them eagerly wastes
        startup time and makes an anchor/no-anchor A/B ambiguous.
        """

        required = {self.initial_node_id}
        required.update(
            edge.target
            for edge in self.edges.values()
            if edge.transition_mode.injects_anchor
        )
        return tuple(node_id for node_id in self.nodes if node_id in required)


@dataclass(frozen=True)
class EventProposal:
    request_id: str
    current_node_id: str
    edge_id: str
    confidence: float
    event_id: str | None = None
    observations: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    based_on_chunk: int = 0
    intent: ProposalIntent = ProposalIntent.COMMIT

    @classmethod
    def from_dict(cls, raw: Any) -> "EventProposal":
        data = _mapping(raw, "event_proposal")
        _version(data, "event_proposal")
        _only(
            data,
            {
                "schema_version",
                "request_id",
                "current_node_id",
                "edge_id",
                "confidence",
                "event_id",
                "observations",
                "evidence",
                "based_on_chunk",
                "intent",
            },
            "event_proposal",
        )
        confidence = data.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("event_proposal.confidence must be a number")
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("event_proposal.confidence must be between 0 and 1")
        based_on_chunk = data.get("based_on_chunk")
        if isinstance(based_on_chunk, bool) or not isinstance(based_on_chunk, int):
            raise ValueError("event_proposal.based_on_chunk must be an integer")
        if based_on_chunk < 0:
            raise ValueError("event_proposal.based_on_chunk must be non-negative")
        try:
            intent = ProposalIntent(data.get("intent", "commit"))
        except ValueError as exc:
            raise ValueError("event_proposal.intent must be stage or commit") from exc
        return cls(
            request_id=_string(data.get("request_id"), "event_proposal.request_id"),
            current_node_id=_string(
                data.get("current_node_id"), "event_proposal.current_node_id"
            ),
            edge_id=_string(data.get("edge_id"), "event_proposal.edge_id"),
            confidence=confidence,
            event_id=_optional_string(data.get("event_id"), "event_proposal.event_id"),
            observations=_string_tuple(
                data.get("observations", []), "event_proposal.observations"
            ),
            evidence=_string_tuple(data.get("evidence", []), "event_proposal.evidence"),
            based_on_chunk=based_on_chunk,
            intent=intent,
        )


@dataclass(frozen=True)
class DirectorFrame:
    chunk_id: int
    image_bytes: bytes
    mime_type: str = "image/jpeg"

    def __post_init__(self) -> None:
        if self.chunk_id < 0:
            raise ValueError("director frame chunk_id must be non-negative")
        if not self.image_bytes:
            raise ValueError("director frame image_bytes must not be empty")
        if not self.mime_type.startswith("image/"):
            raise ValueError("director frame mime_type must be an image type")


@dataclass(frozen=True)
class DirectorEdge:
    """Human-authored transition facts that the VLM is allowed to inspect."""

    id: str
    target_node_id: str
    event_id: str | None
    required_observations: tuple[str, ...]
    min_confidence: float
    trigger_type: str = "visual_observation"
    target_title: str | None = None
    target_prompt: str | None = None
    lead_in_prompts: tuple[str, ...] = ()
    lead_in_min_confidence: float | None = None
    transition_mode: str = TransitionMode.PROMPT_ONLY.value


@dataclass(frozen=True)
class DirectorContext:
    story_id: str
    current_node_id: str
    chunk_id: int
    allowed_edge_ids: tuple[str, ...]
    state: Mapping[str, Any]
    observation_epoch: int = 0
    current_node_title: str | None = None
    current_node_prompt: str | None = None
    current_player_goal: str | None = None
    scene_seconds: float | None = None
    idle_seconds: float | None = None
    recent_actions: tuple[str, ...] = ()
    keyframes: tuple[DirectorFrame, ...] = ()
    allowed_edges: tuple[DirectorEdge, ...] = ()
    active_lead_in_edge_id: str | None = None
    lead_in_stage: int | None = None
    lead_in_started_chunk: int | None = None
    lead_in_final_stage: bool = False
    lead_in_final_stage_started_chunk: int | None = None
    lead_in_final_stage_generated_chunks: int = 0
    lead_in_fresh_keyframe_count: int = 0
    lead_in_recheck: bool = False

    def __post_init__(self) -> None:
        for value, name in (
            (self.lead_in_final_stage, "lead_in_final_stage"),
            (self.lead_in_recheck, "lead_in_recheck"),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"director context {name} must be a boolean")
        if isinstance(self.observation_epoch, bool) or not isinstance(
            self.observation_epoch, int
        ):
            raise ValueError("director context observation_epoch must be an integer")
        if self.observation_epoch < 0:
            raise ValueError(
                "director context observation_epoch must be non-negative"
            )
        for value, name in (
            (
                self.lead_in_final_stage_generated_chunks,
                "lead_in_final_stage_generated_chunks",
            ),
            (
                self.lead_in_fresh_keyframe_count,
                "lead_in_fresh_keyframe_count",
            ),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"director context {name} must be an integer")
            if value < 0:
                raise ValueError(
                    f"director context {name} must be non-negative"
                )
        if self.lead_in_final_stage_started_chunk is not None:
            value = self.lead_in_final_stage_started_chunk
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    "director context lead_in_final_stage_started_chunk "
                    "must be an integer or null"
                )
            if value < 0:
                raise ValueError(
                    "director context lead_in_final_stage_started_chunk "
                    "must be non-negative"
                )
        if self.lead_in_recheck and not self.lead_in_final_stage:
            raise ValueError(
                "director context lead_in_recheck requires final lead-in stage"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "story_id": self.story_id,
            "current_node_id": self.current_node_id,
            "chunk_id": self.chunk_id,
            "observation_epoch": self.observation_epoch,
            "allowed_edge_ids": list(self.allowed_edge_ids),
            "state": dict(self.state),
            "current_node_title": self.current_node_title,
            "current_node_prompt": self.current_node_prompt,
            "current_player_goal": self.current_player_goal,
            "scene_seconds": self.scene_seconds,
            "idle_seconds": self.idle_seconds,
            "active_lead_in_edge_id": self.active_lead_in_edge_id,
            "lead_in_stage": self.lead_in_stage,
            "lead_in_started_chunk": self.lead_in_started_chunk,
            "lead_in_final_stage": self.lead_in_final_stage,
            "lead_in_final_stage_started_chunk": (
                self.lead_in_final_stage_started_chunk
            ),
            "lead_in_final_stage_generated_chunks": (
                self.lead_in_final_stage_generated_chunks
            ),
            "lead_in_fresh_keyframe_count": self.lead_in_fresh_keyframe_count,
            "lead_in_recheck": self.lead_in_recheck,
            "recent_actions": list(self.recent_actions),
            "keyframes": [
                {
                    "chunk_id": frame.chunk_id,
                    "mime_type": frame.mime_type,
                    "byte_length": len(frame.image_bytes),
                }
                for frame in self.keyframes
            ],
        }
