"""Optional within-scene prompt pulses; never a story transition or camera input.

All text is authored and encoded before generation. A story prompt change wins
at the same boundary and cancels the old restore, including a same-node stage
or timeout. Timing counts generated chunks, not wall time or recorder FPS.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import threading


PLAIN_NODE = "__plain__"


@dataclass(frozen=True)
class SceneBridgeConfig:
    story_id: str | None
    details_by_node: dict[str, str]
    interval_chunks: int = 16
    duration_chunks: int = 4

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError("scene bridge config must be an object")
        allowed = {"schema_version", "story_id", "details_by_node",
                   "interval_chunks", "duration_chunks"}
        if set(value) - allowed:
            raise ValueError(f"unknown scene bridge fields: {sorted(set(value) - allowed)}")
        if type(value.get("schema_version")) is not int or value["schema_version"] != 1:
            raise ValueError("scene bridge schema_version must be 1")
        if "story_id" not in value:
            raise ValueError("scene bridge story_id is required (null for plain WASD)")
        story_id = value["story_id"]
        if story_id is not None and (not isinstance(story_id, str) or not story_id.strip()):
            raise ValueError("scene bridge story_id must be a nonempty string or null")
        interval, duration = value.get("interval_chunks", 16), value.get("duration_chunks", 4)
        if any(type(n) is not int or n <= 0 for n in (interval, duration)):
            raise ValueError("scene bridge intervals must be positive integers")
        if duration >= interval:
            raise ValueError("scene bridge duration must be shorter than its interval")
        details = value.get("details_by_node")
        if not isinstance(details, dict) or not details:
            raise ValueError("scene bridge details_by_node must be a nonempty object")
        if any(not isinstance(k, str) or not k.strip() or not isinstance(v, str)
               or not v.strip() for k, v in details.items()):
            raise ValueError("scene bridge node IDs and details must be nonempty strings")
        if story_id is None and set(details) != {PLAIN_NODE}:
            raise ValueError(f"plain WASD bridge must use only {PLAIN_NODE}")
        return cls(story_id, {k: v.strip() for k, v in details.items()}, interval, duration)

    @classmethod
    def from_json_file(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return {"schema_version": 1, "story_id": self.story_id,
                "details_by_node": dict(self.details_by_node),
                "interval_chunks": self.interval_chunks,
                "duration_chunks": self.duration_chunks}


class SceneBridgeController:
    def __init__(self, config, *, graph=None, prompt=None):
        self.config = config
        if graph is None:
            if config.story_id is not None or not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("plain WASD requires an unscoped bridge and a source prompt")
            bases = {PLAIN_NODE: prompt}
            initial_node = PLAIN_NODE
        else:
            if config.story_id != graph.story_id:
                raise ValueError("scene bridge story_id does not match the graph")
            if any(node.startswith("scene_bridge:") for node in graph.nodes):
                raise ValueError("scene_bridge: is reserved for bridge prompt keys")
            bases = {node.id: graph.conditioned_prompt(node) for node in graph.nodes.values()}
            initial_node = graph.initial_node_id
        unknown = set(config.details_by_node) - set(bases)
        if unknown:
            raise ValueError(f"scene bridge has unknown nodes: {sorted(unknown)}")
        self._catalog = {}
        for node, detail in config.details_by_node.items():
            self._catalog[self.key(node, "base")] = bases[node]
            self._catalog[self.key(node, "detail")] = f"{bases[node].rstrip()} {detail}"
        self._prepared = None
        self._lock = threading.RLock()
        self._node = initial_node
        self._active_until = None
        self._next_chunk = config.interval_chunks
        self._last_chunk = -1
        self._suspended = False

    @staticmethod
    def key(node, kind):
        return f"scene_bridge:{node}:{kind}"

    def prompt_catalog(self):
        return dict(self._catalog)

    def bind_session(self, pipe, session):
        if self._prepared is not None or session.chunk_id != 0:
            raise RuntimeError("scene bridge must bind once before the first chunk")
        self._prepared = {key: pipe.session_prepare_prompt(session, text)
                          for key, text in self._catalog.items()}

    def at_boundary(self, pipe, session, *, node_id=None,
                    transition_active=False, prompt_overridden=False):
        with self._lock:
            if self._prepared is None:
                raise RuntimeError("scene bridge is not bound")
            chunk = session.chunk_id
            if chunk < self._last_chunk:
                raise RuntimeError("scene bridge chunk clock moved backwards")
            self._last_chunk = chunk
            node_id = node_id if node_id is not None else PLAIN_NODE
            if node_id != self._node or transition_active or prompt_overridden:
                cancelled = self._active_until is not None
                old_node = self._node
                self._node = node_id
                self._active_until = None
                self._next_chunk = chunk + self.config.interval_chunks
                self._suspended = bool(transition_active)
                # The story controller has already installed its prompt. In
                # particular, NEVER restore the old scene at its former deadline.
                return ({"action": "cancel", "node_id": old_node,
                         "before_chunk": chunk, "prompt_key": None,
                         "reason": "story_prompt_priority"} if cancelled else None)
            self._suspended = False
            if node_id not in self.config.details_by_node:
                return None
            action = kind = None
            if self._active_until is not None:
                if chunk >= self._active_until:
                    action, kind = "restore", "base"
            elif chunk >= self._next_chunk:
                action, kind = "apply", "detail"
            if action is None:
                return None
            key = self.key(node_id, kind)
            pipe.session_apply_prepared_prompt(session, self._prepared[key])
            if action == "apply":
                self._active_until = chunk + self.config.duration_chunks
                self._next_chunk = chunk + self.config.interval_chunks
            else:
                self._active_until = None
            return {"action": action, "node_id": node_id, "before_chunk": chunk,
                    "prompt_key": key, "active_until_chunk": self._active_until,
                    "next_bridge_chunk": self._next_chunk}

    def status(self):
        with self._lock:
            supported = self._node in self.config.details_by_node
            return {"enabled": True, "node_id": self._node,
                    "configured_for_node": supported,
                    "active": self._active_until is not None,
                    "suspended_for_transition": self._suspended,
                    "active_until_chunk": self._active_until,
                    "next_bridge_chunk": self._next_chunk if supported else None,
                    "interval_chunks": self.config.interval_chunks,
                    "duration_chunks": self.config.duration_chunks,
                    "clock": "generated_chunks"}
