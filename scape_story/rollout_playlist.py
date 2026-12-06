"""Validated sequential rollout playlist configuration."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import StoryGraph


_SCENARIO_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return dict(value)


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class RolloutScenario:
    id: str
    title: str
    title_ko: str
    story_graph_path: Path
    image_path: Path
    graph: StoryGraph

    def public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "title_ko": self.title_ko,
            "story_id": self.graph.story_id,
            "node_count": len(self.graph.nodes),
        }


@dataclass(frozen=True)
class RolloutPlaylist:
    id: str
    title: str
    scenarios: tuple[RolloutScenario, ...]
    source_path: Path

    @classmethod
    def from_json_file(cls, path: str | Path) -> "RolloutPlaylist":
        source_path = Path(path).resolve()
        data = _mapping(
            json.loads(source_path.read_text(encoding="utf-8")),
            "rollout_playlist",
        )
        allowed = {"schema_version", "playlist_id", "title", "scenarios"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"rollout_playlist has unknown fields: {unknown}")
        if data.get("schema_version") != 1:
            raise ValueError("rollout_playlist.schema_version must be 1")
        raw_scenarios = data.get("scenarios")
        if not isinstance(raw_scenarios, list) or not raw_scenarios:
            raise ValueError("rollout_playlist.scenarios must be a non-empty array")

        scenarios = []
        seen_ids = set()
        for index, raw in enumerate(raw_scenarios):
            item = _mapping(raw, f"rollout_playlist.scenarios[{index}]")
            scenario_allowed = {"id", "title", "title_ko", "story_graph", "image"}
            scenario_unknown = sorted(set(item) - scenario_allowed)
            if scenario_unknown:
                raise ValueError(
                    f"rollout_playlist.scenarios[{index}] has unknown fields: "
                    f"{scenario_unknown}"
                )
            scenario_id = _string(item.get("id"), f"scenario[{index}].id")
            if not _SCENARIO_ID.fullmatch(scenario_id):
                raise ValueError(
                    f"scenario[{index}].id must contain lowercase letters, "
                    "digits, and hyphens"
                )
            if scenario_id in seen_ids:
                raise ValueError(f"duplicate rollout scenario id: {scenario_id}")
            seen_ids.add(scenario_id)
            graph_path = (
                source_path.parent
                / _string(item.get("story_graph"), f"scenario[{index}].story_graph")
            ).resolve()
            image_path = (
                source_path.parent
                / _string(item.get("image"), f"scenario[{index}].image")
            ).resolve()
            if not graph_path.is_file():
                raise FileNotFoundError(f"rollout graph does not exist: {graph_path}")
            if not image_path.is_file():
                raise FileNotFoundError(f"rollout image does not exist: {image_path}")
            graph = StoryGraph.from_json_file(graph_path)
            for node in graph.nodes.values():
                anchor = graph.anchor_file(node)
                if anchor is not None and not anchor.is_file():
                    raise FileNotFoundError(f"story anchor does not exist: {anchor}")
            scenarios.append(
                RolloutScenario(
                    id=scenario_id,
                    title=_string(item.get("title"), f"scenario[{index}].title"),
                    title_ko=_string(
                        item.get("title_ko"), f"scenario[{index}].title_ko"
                    ),
                    story_graph_path=graph_path,
                    image_path=image_path,
                    graph=graph,
                )
            )
        return cls(
            id=_string(data.get("playlist_id"), "rollout_playlist.playlist_id"),
            title=_string(data.get("title"), "rollout_playlist.title"),
            scenarios=tuple(scenarios),
            source_path=source_path,
        )

    def scenario(self, scenario_id: str) -> RolloutScenario:
        for scenario in self.scenarios:
            if scenario.id == scenario_id:
                return scenario
        raise KeyError(scenario_id)

    def next_scenario_id(self, completed: set[str]) -> str | None:
        for scenario in self.scenarios:
            if scenario.id not in completed:
                return scenario.id
        return None
