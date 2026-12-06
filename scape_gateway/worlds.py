"""Turn a scape-product world export into a LingBot story bundle.

The product keeps authored worlds in its own Postgres and exports them with
`GET /api/worlds/{id}/export/story-graph` (scape-product
`api/app/routers/runtime.py`)::

    {"graph": {"title", "active_scene_id",
               "scenes": {id: {"world_prompt", "summary", "expected_visuals",
                               "important_objects",
                               "transition_triggers": [{"id", "condition",
                                                        "next_scene_id"}]}}},
     "key_images": {scene_id: url},
     "story": "..."}

That shape targets the SANA-WM runtime. This module maps it onto
`scape_story.contracts.StoryGraph` and packs graph + images into one tar.gz
the pod downloads at start. The product DB stays the source of truth; the
bundle is an immutable per-session snapshot.

Every image is center-cropped and resized to exactly 832x480. LingBot's
torch.compile cache is keyed by output shape, and 832x480 maps to itself
under `aligned_output_size(..., 480*832)`, so every world reuses one warm
cache instead of paying a ~27 minute cold compile per aspect ratio.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import re
import tarfile
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping

from PIL import Image, UnidentifiedImageError

from scape_story.contracts import SCHEMA_VERSION, StoryGraph

from .landmarks import landmarks_of
from .lead_ins import EdgeCue, template_cue, transitions

CANONICAL_SIZE = (832, 480)
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_SCENES = 64
# Held-forward chunks before movement stages the first exit's lead-in (it can
# no longer commit an edge; see lead_ins). 12 chunks is ~24 s of play at the
# pods' chunk_size 4 (~2 s per 16-frame chunk on an H100), what 14 chunks of
# 3 were.
DEFAULT_NAVIGATION_FALLBACK_CHUNKS = 12
DEFAULT_PASSAGE_CHUNKS = 2
# Commit threshold of the hand-authored live graphs; lead-in staging uses its
# own lower threshold (lead_ins.LEAD_IN_SCHEDULE).
DEFAULT_EDGE_MIN_CONFIDENCE = 0.82

ImageFetcher = Callable[[str], Awaitable[bytes]]


class WorldError(ValueError):
    """The export cannot be played; the message is safe to show the caller."""


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorldError(f"{name} must be a non-empty string")
    return value.strip()


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def convert_export(
    export: Mapping[str, Any],
    *,
    navigation_fallback_chunks: int = DEFAULT_NAVIGATION_FALLBACK_CHUNKS,
    min_confidence: float = DEFAULT_EDGE_MIN_CONFIDENCE,
    cues: Mapping[str, EdgeCue] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return (LingBot story graph dict, {scene_id: image source}).

    Every edge gets a lead-in: `cues` from LeadInService (Qwen-authored),
    otherwise a template cue. The edge then waits for Qwen to see the cue's
    observation; nothing commits it on a timer or on movement alone.
    """

    if not isinstance(export, Mapping):
        raise WorldError("world export must be an object")
    graph = export.get("graph")
    if not isinstance(graph, Mapping):
        raise WorldError("world export is missing graph")
    scenes = graph.get("scenes")
    if not isinstance(scenes, Mapping) or not scenes:
        raise WorldError("graph.scenes must be a non-empty object")
    if len(scenes) > MAX_SCENES:
        raise WorldError(f"graph has {len(scenes)} scenes; at most {MAX_SCENES} are supported")
    entry = _text(graph.get("active_scene_id"), "graph.active_scene_id")
    if entry not in scenes:
        raise WorldError("graph.active_scene_id is not one of graph.scenes")
    raw_images = export.get("key_images") or {}
    if not isinstance(raw_images, Mapping):
        raise WorldError("key_images must be an object")
    images = {
        str(scene_id): source.strip()
        for scene_id, source in raw_images.items()
        if scene_id in scenes and isinstance(source, str) and source.strip()
    }
    if entry not in images:
        raise WorldError("the entry scene needs a key image (it is the first frame)")

    fallback_cues = {t.edge_id: t for t in transitions(export)}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    edge_ids: set[str] = set()
    for scene_id, scene in scenes.items():
        if not isinstance(scene, Mapping):
            raise WorldError(f"scene {scene_id} must be an object")
        prompt = _text(scene.get("world_prompt") or scene.get("summary"),
                       f"scene {scene_id} world_prompt")
        title = (scene.get("summary") or "").strip() if isinstance(scene.get("summary"), str) else ""
        metadata: dict[str, Any] = {
            "title": title[:120] or scene_id,
            "expected_visuals": _strings(scene.get("expected_visuals")),
            "important_objects": _strings(scene.get("important_objects")),
        }
        first_edge: tuple[str, str] | None = None
        for index, trigger in enumerate(scene.get("transition_triggers") or []):
            if not isinstance(trigger, Mapping):
                raise WorldError(f"scene {scene_id} trigger {index} must be an object")
            target = _text(trigger.get("next_scene_id"), f"scene {scene_id} trigger next_scene_id")
            if target not in scenes:
                raise WorldError(f"scene {scene_id} points to unknown scene {target}")
            edge_id = str(trigger.get("id") or f"{scene_id}-{index}")
            if edge_id in edge_ids:
                raise WorldError(f"duplicate transition id {edge_id}")
            edge_ids.add(edge_id)
            _text(trigger.get("condition"), f"transition {edge_id} condition")
            cue = (cues or {}).get(edge_id) or template_cue(fallback_cues[edge_id])
            observation = cue.observation
            # A scene with a key image starts from it: objects that a lead-in
            # conjures stay glued to the screen and vanish after a
            # prompt-only swap, while the same object in a key image stays
            # put in the world and can be walked to (2026-09-27 turning
            # tests, docs/DEPLOYMENT.md §18). A portal passage also cannot
            # grow out of the old scene's memory (§17). Without a key image
            # the newest visual chunks are kept and only the prompt swaps.
            edge: dict[str, Any] = {
                "id": edge_id,
                "source": scene_id,
                "target": target,
                "transition_mode": "anchor_reset_kv" if target in images else "prompt_keep_recent",
                "trigger_type": "visual_observation",
                "required_observations": [observation],
                "min_confidence": min_confidence,
                "lead_in": cue.lead_in(),
            }
            # Optional: a few chunks of moving into the opening between the
            # commit and the cut to the target's key image.
            if trigger.get("passage_prompt") and target in images:
                edge["passage_prompt"] = _text(
                    trigger["passage_prompt"], f"transition {edge_id} passage_prompt")
                edge["passage_chunks"] = trigger.get("passage_chunks", DEFAULT_PASSAGE_CHUNKS)
            edges.append(edge)
            if first_edge is None:
                first_edge = (edge_id, observation)
        if (first_edge is not None and navigation_fallback_chunks > 0
                and len(scene.get("transition_triggers") or []) == 1):
            # Walking forward long enough stages the exit's lead-in, so its
            # cue appears even if the director has not staged it yet; the
            # edge still commits only when Qwen sees the cue. A scene with
            # several exits gets no such timer: walking forward does not say
            # which exit the player means, and a staged cue pulls the picture
            # to its own exit (fork pilot, 2026-10-11).
            metadata["forward_reveal_edge_id"] = first_edge[0]
            metadata["forward_reveal_chunks"] = int(navigation_fallback_chunks)
            metadata["forward_reveal_observation"] = first_edge[1]
        node: dict[str, Any] = {"id": str(scene_id), "prompt": prompt, "metadata": metadata}
        if scene_id in images:
            node["anchor_path"] = f"anchors/{scene_id}.png"
        nodes.append(node)

    story_graph = {
        "schema_version": SCHEMA_VERSION,
        "story_id": _story_id(graph.get("title")),
        "initial_node_id": entry,
        "nodes": nodes,
        "edges": edges,
    }
    # Structural validation (unknown fields, duplicate ids, dangling edges).
    try:
        StoryGraph.from_dict(story_graph)
    except ValueError as exc:
        raise WorldError(f"converted graph is invalid: {exc}") from exc
    return story_graph, images


def _story_id(title: Any) -> str:
    base = title if isinstance(title, str) and title.strip() else "scape-world"
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")
    return slug[:60] or "scape-world"


def normalize_image(data: bytes) -> bytes:
    """Center-crop to 832:480 and resize to exactly 832x480 PNG."""

    try:
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise WorldError("key image is not a readable image") from exc
    target_w, target_h = CANONICAL_SIZE
    width, height = image.size
    if width * target_h > height * target_w:  # too wide: crop the sides
        new_w = height * target_w // target_h
        left = (width - new_w) // 2
        image = image.crop((left, 0, left + new_w, height))
    else:  # too tall: crop top and bottom
        new_h = width * target_h // target_w
        top = (height - new_h) // 2
        image = image.crop((0, top, width, top + new_h))
    image = image.resize(CANONICAL_SIZE, Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def decode_data_url(source: str) -> bytes | None:
    """Bytes of a base64 `data:image/...` URL, or None for other sources."""

    if not source.startswith("data:"):
        return None
    header, sep, payload = source.partition(",")
    if not sep or ";base64" not in header or not header[5:].startswith("image/"):
        raise WorldError("only base64 data:image/... URLs are supported")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise WorldError("data URL is not valid base64") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise WorldError("key image is too large")
    return data


@dataclass(frozen=True)
class WorldBundle:
    data: bytes
    sha256: str
    story_id: str
    title: str
    scene_count: int
    edge_count: int
    initial_node_id: str
    # edge id -> {"hint", "source", "landmark"?, "kind"?} for the arrival check.
    hints: Mapping[str, Mapping[str, str]] = field(default_factory=dict)


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    info.mtime = 0  # deterministic archive for identical inputs
    tar.addfile(info, io.BytesIO(data))


async def build_bundle(
    export: Mapping[str, Any],
    fetch_image: ImageFetcher,
    *,
    navigation_fallback_chunks: int = DEFAULT_NAVIGATION_FALLBACK_CHUNKS,
    cues: Mapping[str, EdgeCue] | None = None,
) -> WorldBundle:
    """Convert, fetch and normalize every key image, and pack the pod bundle.

    Layout: graph.json, entry.png (first frame), anchors/<scene_id>.png,
    manifest.json. The pod runs wasd_server with
    `--story-graph graph.json --image entry.png`.
    """

    graph, sources = convert_export(
        export, navigation_fallback_chunks=navigation_fallback_chunks, cues=cues)
    anchors: dict[str, bytes] = {}
    for scene_id, source in sources.items():
        raw = decode_data_url(source)
        if raw is None:
            if not source.startswith("https://"):
                raise WorldError(f"key image for scene {scene_id} must be an https or data URL")
            raw = await fetch_image(source)
        anchors[scene_id] = normalize_image(raw)

    title = export["graph"].get("title") if isinstance(export["graph"].get("title"), str) else ""
    manifest = {
        "schema_version": 1,
        "canonical_size": list(CANONICAL_SIZE),
        "story_id": graph["story_id"],
        "title": title,
        "initial_node_id": graph["initial_node_id"],
        "files": {
            f"anchors/{scene_id}.png": hashlib.sha256(data).hexdigest()
            for scene_id, data in sorted(anchors.items())
        },
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        _add(tar, "graph.json", json.dumps(graph, ensure_ascii=False, indent=2).encode("utf-8"))
        _add(tar, "entry.png", anchors[graph["initial_node_id"]])
        for scene_id, data in sorted(anchors.items()):
            _add(tar, f"anchors/{scene_id}.png", data)
        _add(tar, "manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
    data = buffer.getvalue()
    return WorldBundle(
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        story_id=graph["story_id"],
        title=title,
        scene_count=len(graph["nodes"]),
        edge_count=len(graph["edges"]),
        initial_node_id=graph["initial_node_id"],
        hints={
            t.edge_id: {"hint": t.condition, "source": f"{t.source_summary}. {t.source_prompt}",
                        **landmarks_of(export).get(t.edge_id, {})}
            for t in transitions(export) if t.condition
        },
    )
