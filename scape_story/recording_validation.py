"""Validation shared by the live server and the command-line checker."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


BASE_REQUIRED = (
    "manifest.json",
    "inputs.jsonl",
    "stream.jsonl",
    "controls.jsonl",
    "server.log",
    "checksums.sha256",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_live_recording(session_dir: Path) -> list[str]:
    session_dir = Path(session_dir).resolve()
    errors = []
    manifest_path = session_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return [f"invalid manifest: {exc}"]
    if not isinstance(manifest, dict):
        return ["invalid manifest: expected an object"]

    def artifact_path(relative):
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            errors.append(f"invalid artifact path: {relative!r}")
            return None
        path = session_dir / relative
        if ".." in Path(relative).parts or not path.resolve().is_relative_to(session_dir):
            errors.append(f"artifact path leaves session directory: {relative!r}")
            return None
        return path

    def count(name):
        value = manifest.get(name, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            errors.append(f"invalid manifest count: {name}")
            return 0
        return value

    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, dict):
        errors.append("invalid manifest artifacts: expected an object")
        artifacts = {}
    metadata = manifest.get("metadata", {})
    if not isinstance(metadata, dict):
        errors.append("invalid manifest metadata: expected an object")
        metadata = {}

    for relative in BASE_REQUIRED:
        path = session_dir / relative
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing or empty artifact: {relative}")
    video_path = artifacts.get("video")
    if video_path:
        path = artifact_path(video_path)
        if path is not None and (not path.is_file() or path.stat().st_size == 0):
            errors.append(f"missing or empty artifact: {video_path}")
    input_count = count("input_records")
    frame_count = count("output_frames")
    if input_count <= 0:
        errors.append("manifest has no input records")
    if frame_count <= 0:
        errors.append("manifest has no output frames")
    wire_files = list((session_dir / "wire").glob("chunk_*.json"))
    if not wire_files:
        errors.append("no exact WebSocket wire payloads were recorded")
    frame_files = list((session_dir / "frames").glob("frame_*.jpg"))
    if not frame_files:
        errors.append("no exact generated JPEG frames were recorded")
    if len(frame_files) != frame_count:
        errors.append(
            "generated frame count differs from manifest: "
            f"files={len(frame_files)} manifest={manifest.get('output_frames', 0)}"
        )
    if manifest.get("status") != "closed":
        errors.append(f"session did not close cleanly: {manifest.get('status')}")
    if metadata.get("qwen_enabled"):
        qwen_path = session_dir / "qwen_calls.jsonl"
        if not qwen_path.is_file() or qwen_path.stat().st_size == 0:
            errors.append("Qwen was enabled but qwen_calls.jsonl is empty")

    checksum_path = session_dir / "checksums.sha256"
    indexed = set()
    if checksum_path.is_file():
        try:
            checksum_lines = checksum_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            errors.append(f"invalid checksums: {exc}")
            checksum_lines = []
        for line_number, line in enumerate(
            checksum_lines,
            start=1,
        ):
            try:
                expected, relative = line.split("  ", 1)
            except ValueError:
                errors.append(f"malformed checksum line {line_number}")
                continue
            path = artifact_path(relative)
            if path is None:
                continue
            if not re.fullmatch(r"[0-9a-f]{64}", expected):
                errors.append(f"invalid checksum digest on line {line_number}")
                continue
            canonical = path.relative_to(session_dir).as_posix()
            if canonical in indexed:
                errors.append(f"duplicate checksum entry: {canonical}")
            indexed.add(canonical)
            if not path.is_file():
                errors.append(f"checksummed file is missing: {relative}")
            elif sha256_file(path) != expected:
                errors.append(f"checksum mismatch: {relative}")
    # Verifying only listed entries lets a truncated index silently omit a
    # modified frame or audit file. Every recorded file must be covered.
    for path in sorted(session_dir.rglob("*")):
        if not path.is_file() or path == checksum_path:
            continue
        relative = path.relative_to(session_dir).as_posix()
        if not path.resolve().is_relative_to(session_dir):
            errors.append(f"artifact path leaves session directory: {relative!r}")
        elif relative not in indexed:
            errors.append(f"artifact missing from checksum index: {relative}")
    return errors
