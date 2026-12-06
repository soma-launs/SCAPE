#!/usr/bin/env python3
"""Ingest one long story and optionally generate a SCAPE StoryGraph (Muse on OpenRouter by default, or Bedrock Qwen)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scape_story import BedrockQwenStoryGraphGenerator, StoryGraph
from scape_story.source_ingest import fetch_story_text, normalize_story_text


DEFAULT_OUTPUT_DIR = Path("result/long-story-graph")


def read_input(path: str) -> str:
    if path == "-":
        return normalize_story_text(sys.stdin.read())
    return normalize_story_text(Path(path).read_text(encoding="utf-8"))


def attributed_source(
    body: str,
    *,
    title: str | None,
    author: str | None,
    source_url: str | None,
    license_name: str | None,
    retrieved_at: str,
) -> str:
    fields = [
        ("Title", title),
        ("Author", author),
        ("Source", source_url),
        ("License", license_name),
        ("Retrieved", retrieved_at),
    ]
    header = "\n".join(f"{name}: {value}" for name, value in fields if value)
    return f"{header}\n\n---\n\n{body}\n" if header else f"{body}\n"


def graph_to_dict(graph: StoryGraph) -> dict:
    return {
        "schema_version": 1,
        "story_id": graph.story_id,
        "initial_node_id": graph.initial_node_id,
        "background_prompt": graph.background_prompt or None,
        "nodes": [
            {
                "id": node.id,
                "prompt": node.prompt,
                "anchor_path": node.anchor_path,
                "metadata": dict(node.metadata),
            }
            for node in graph.nodes.values()
        ],
        "edges": [
            {
                "id": edge.id,
                "source": edge.source,
                "target": edge.target,
                "transition_mode": edge.transition_mode.value,
                "event_id": edge.event_id,
                "required_observations": list(edge.required_observations),
                "required_state": dict(edge.required_state),
                "state_updates": dict(edge.state_updates),
                "trigger_type": edge.trigger_type,
                "min_confidence": edge.min_confidence,
                "hint": edge.hint,
                "lead_in": (
                    {
                        "prompts": list(edge.lead_in.prompts),
                        "stage_interval_chunks": (
                            edge.lead_in.stage_interval_chunks
                        ),
                        "timeout_chunks": edge.lead_in.timeout_chunks,
                        "stage_after_seconds": list(
                            edge.lead_in.stage_after_seconds
                        ),
                        "timeout_seconds": edge.lead_in.timeout_seconds,
                        "idle_acceleration": (
                            {
                                "after_seconds": (
                                    edge.lead_in.idle_acceleration.after_seconds
                                ),
                                "multiplier": (
                                    edge.lead_in.idle_acceleration.multiplier
                                ),
                            }
                            if edge.lead_in.idle_acceleration is not None
                            else None
                        ),
                        "min_confidence": edge.lead_in.min_confidence,
                    }
                    if edge.lead_in is not None
                    else None
                ),
            }
            for edge in graph.edges.values()
        ],
    }


def anchor_manifest(graph: StoryGraph, graph_dir: Path) -> dict:
    """Describe optional anchor assets beside a generated graph."""

    anchors = []
    for node in graph.nodes.values():
        relative_path = node.anchor_path
        resolved = None
        exists = False
        if relative_path is not None:
            path = Path(relative_path)
            resolved_path = path if path.is_absolute() else graph_dir / path
            resolved = str(resolved_path.resolve())
            exists = resolved_path.is_file()
        anchors.append(
            {
                "node_id": node.id,
                "anchor_path": relative_path,
                "resolved_path": resolved,
                "exists": exists,
            }
        )
    return {
        "story_id": graph.story_id,
        "all_nodes_have_anchor_paths": all(
            item["anchor_path"] is not None for item in anchors
        ),
        "all_anchor_files_exist": all(
            item["exists"] for item in anchors if item["anchor_path"] is not None
        ),
        "anchors": anchors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch/read one long story, preserve attribution, and optionally call "
            "Bedrock Qwen to create a runtime-valid StoryGraph."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="HTML or plain-text source URL")
    source.add_argument(
        "--input",
        help="UTF-8 text file, or - to accept pasted text on stdin",
    )
    parser.add_argument(
        "--append-input",
        action="append",
        default=[],
        help=(
            "append another UTF-8 source document after the primary URL/input; "
            "may be repeated for linked exploration logs"
        ),
    )
    parser.add_argument("--story-id", required=True)
    parser.add_argument("--title")
    parser.add_argument("--author")
    parser.add_argument("--license")
    parser.add_argument("--source-url", help="Attribution URL for local/stdin input")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--provider", choices=("openrouter", "bedrock"), default="openrouter",
                        help="openrouter (key from SSM /scape-gateway/openrouter-api-key, "
                             "profile launs) or bedrock")
    parser.add_argument("--region", default="us-east-1", help="Bedrock region")
    parser.add_argument("--model-id", default=None,
                        help="default: meta/muse-spark-1.3-contributor on OpenRouter (best "
                             "graphs in the 2026-09-27 comparison), qwen.qwen3-vl-235b-a22b "
                             "on Bedrock")
    parser.add_argument("--min-nodes", type=int, default=6)
    parser.add_argument("--max-nodes", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=None, help="output cap (default none)")
    parser.add_argument(
        "--anchor-dir",
        default="anchors",
        help=(
            "portable directory for scene PNGs when an anchored mode is "
            "explicitly selected (default: anchors)"
        ),
    )
    parser.add_argument(
        "--anchor-transition-mode",
        choices=(
            "prompt_only",
            "prompt_keep_recent",
            "anchor_keep_kv",
            "anchor_reset_kv",
        ),
        default="prompt_only",
        help=(
            "host-owned transition policy for generated edges "
            "(default: prompt_only, with no per-node anchors)"
        ),
    )
    parser.add_argument(
        "--require-anchor-files",
        action="store_true",
        help=(
            "fail after graph generation when any explicitly planned scene "
            "anchor PNG is missing; the command never creates anchor images"
        ),
    )
    parser.add_argument(
        "--granularity",
        choices=("scene", "investigation_step"),
        default="scene",
        help=(
            "Use investigation_step to preserve individual instructions, "
            "interactions, observations, and return beats as separate nodes"
        ),
    )
    parser.add_argument(
        "--focus-beat",
        action="append",
        default=[],
        help=(
            "source-grounded visual beat that must remain a distinct node; "
            "may be repeated"
        ),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform the paid Bedrock call; otherwise only ingest and report",
    )
    args = parser.parse_args()
    if args.model_id is None:
        args.model_id = ("meta/muse-spark-1.3-contributor" if args.provider == "openrouter"
                         else "qwen.qwen3-vl-235b-a22b")
    return args


def main() -> int:
    args = parse_args()
    source_url = args.source_url or args.url
    body = fetch_story_text(args.url) if args.url else read_input(args.input)
    appended = [read_input(path) for path in args.append_input]
    if appended:
        body = normalize_story_text("\n\n".join([body, *appended]))
    if not body:
        raise ValueError("source story is empty")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    source_text = attributed_source(
        body,
        title=args.title,
        author=args.author,
        source_url=source_url,
        license_name=args.license,
        retrieved_at=retrieved_at,
    )
    source_path = output_dir / "source.txt"
    source_path.write_text(source_text, encoding="utf-8")

    report = {
        "story_id": args.story_id,
        "title": args.title,
        "author": args.author,
        "source_url": source_url,
        "license": args.license,
        "retrieved_at": retrieved_at,
        "source_path": str(source_path),
        "source_characters": len(body),
        "source_words": len(body.split()),
        "appended_source_paths": [str(Path(path).resolve()) for path in args.append_input],
        "source_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "model_id": args.model_id,
        "region": args.region,
        "granularity": args.granularity,
        "focus_beats": list(args.focus_beat),
        "anchor_dir": args.anchor_dir,
        "anchor_transition_mode": args.anchor_transition_mode,
        "executed": False,
    }
    report_path = output_dir / "run.json"

    if not args.execute:
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"Ingested {len(body):,} characters / {len(body.split()):,} words "
            f"to {source_path}"
        )
        print("Bedrock was not called. Add --execute after reviewing the source.")
        return 0

    options = dict(
        max_tokens=args.max_tokens,
        minimum_nodes=args.min_nodes,
        maximum_nodes=args.max_nodes,
        granularity=args.granularity,
        focus_beats=tuple(args.focus_beat),
        anchor_dir=args.anchor_dir,
        anchor_transition_mode=args.anchor_transition_mode,
    )
    if args.provider == "openrouter":
        from scape_story.openrouter import OpenRouterConverseClient, openrouter_key_from_ssm

        generator = BedrockQwenStoryGraphGenerator(
            OpenRouterConverseClient(openrouter_key_from_ssm(profile="launs"),
                                     timeout_seconds=300),
            model_id=args.model_id, **options)
    else:
        generator = BedrockQwenStoryGraphGenerator.from_boto3(
            region_name=args.region, model_id=args.model_id, **options)
    graph = generator.generate(
        body,
        story_id=args.story_id,
        title=args.title,
        source_url=source_url,
    )
    graph_path = output_dir / "story_graph.json"
    graph_path.write_text(
        json.dumps(graph_to_dict(graph), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = anchor_manifest(graph, output_dir)
    anchor_manifest_path = output_dir / "anchor_manifest.json"
    anchor_manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    call = generator.last_call
    report.update(
        {
            "executed": True,
            "graph_path": str(graph_path),
            "node_count": len(graph.nodes),
            "edge_count": len(graph.edges),
            "anchor_manifest_path": str(anchor_manifest_path),
            "all_anchor_files_exist": manifest["all_anchor_files_exist"],
            "latency_ms": call.latency_ms if call else None,
            "bedrock_request_id": call.bedrock_request_id if call else None,
            "usage": dict(call.usage) if call else {},
        }
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.require_anchor_files and not manifest["all_anchor_files_exist"]:
        missing = [
            item["anchor_path"]
            for item in manifest["anchors"]
            if not item["exists"]
        ]
        raise FileNotFoundError(
            "generated graph requires missing scene anchors: "
            + ", ".join(str(path) for path in missing)
        )
    print(
        f"Generated {len(graph.nodes)} nodes / {len(graph.edges)} edges "
        f"at {graph_path}"
    )
    if call:
        print(
            f"Bedrock latency: {call.latency_ms} ms; "
            f"usage: {json.dumps(dict(call.usage), separators=(',', ':'))}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
