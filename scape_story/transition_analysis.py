"""Offline measurements from durable recordings; never infer visual success."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from .recording_validation import validate_live_recording


def _strict_json(text: str) -> Any:
    def invalid(value):
        raise ValueError(f"non-finite JSON number: {value}")
    return json.loads(text, parse_constant=invalid)


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(values)
    def percentile(fraction):
        position = (len(ordered) - 1) * fraction
        low = math.floor(position)
        high = math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return {
        "count": len(values), "min": min(values), "mean": round(mean(values), 3),
        "p50": round(percentile(.5), 3), "p95": round(percentile(.95), 3),
        "max": max(values),
    }


class _Reader:
    def __init__(self, root: Path, errors: list[str]):
        self.root, self.errors = root, errors

    def error(self, label, message):
        self.errors.append(f"{label}: {message}")

    def path(self, relative, label):
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            self.error(label, "expected a relative artifact path")
            return None
        path = self.root / relative
        if ".." in Path(relative).parts or not path.resolve().is_relative_to(self.root):
            self.error(label, "artifact path leaves session directory")
            return None
        return path

    def object(self, value, label):
        if not isinstance(value, dict):
            self.error(label, "expected an object")
            return {}
        return value

    def string(self, value, label):
        if not isinstance(value, str) or not value:
            self.error(label, "expected a non-empty string")
            return None
        return value

    def number(self, value, label, *, integer=False):
        valid = isinstance(value, int) if integer else isinstance(value, (int, float))
        try:
            finite = math.isfinite(value) if valid else False
        except OverflowError:
            finite = False
        if isinstance(value, bool) or not valid or not finite or value < 0:
            self.error(label, "expected a non-negative " + ("integer" if integer else "number"))
            return None
        return value

    def timestamp(self, value, label):
        try:
            date = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if date.utcoffset() is None:
                raise ValueError("timezone is required")
            return date.timestamp()
        except (ValueError, TypeError, AttributeError):
            self.error(label, "expected an ISO timestamp with timezone")
            return None

    def read_json(self, path, label):
        if path is None:
            return {}
        try:
            return self.object(_strict_json(path.read_text(encoding="utf-8")), label)
        except (OSError, UnicodeError, ValueError) as exc:
            self.error(label, str(exc))
            return {}

    def jsonl(self, name, *, optional=False, timestamps=True):
        path = self.root / name
        if optional and not path.exists():
            return []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            self.error(name, str(exc))
            return []
        records = []
        for index, line in enumerate(lines, 1):
            label = f"{name}:{index}"
            try:
                row = self.object(_strict_json(line), label)
            except ValueError as exc:
                self.error(label, str(exc))
                continue
            at = self.timestamp(row.get("recorded_at"), label + ".recorded_at") if timestamps else None
            records.append((row, label, at))
        return records


def _visual_assessment(reader, annotations, session_id, chunks):
    errors = reader.errors
    known_nodes = {chunk["node_id"] for chunk in chunks if chunk["node_id"] is not None}
    visual = {"status": "unmeasured", "source": None, "rated": 0, "successful": 0, "success_rate": None, "annotations": []}
    if annotations is not None:
        annotation_errors_before = len(errors)
        annotation_path = Path(annotations).resolve()
        data = reader.read_json(annotation_path, "annotations")
        if type(data.get("schema_version")) is not int or data.get("schema_version") != 1:
            reader.error("annotations", "schema_version must be 1")
        reader.string(data.get("reviewer"), "annotations.reviewer")
        if data.get("session_id") != session_id:
            reader.error("annotations", "session_id does not match recording directory name")
        ratings = data.get("ratings")
        if not isinstance(ratings, list) or not ratings:
            reader.error("annotations", "ratings must be a non-empty array")
            ratings = []
        rated_nodes = set()
        for raw_rating in ratings:
            rating = reader.object(raw_rating, "annotations.ratings[]")
            node = reader.string(rating.get("node_id"), "annotations.node_id")
            if node not in known_nodes or node in rated_nodes:
                reader.error("annotations", "node_id must be recorded and rated at most once")
            rated_nodes.add(node)
            if type(rating.get("visual_success")) is not bool:
                reader.error("annotations", "visual_success must be a boolean human rating")
            evidence = rating.get("frame_indices")
            if not isinstance(evidence, list) or not evidence:
                reader.error("annotations", "frame_indices must identify reviewed frames")
                evidence = []
            for frame_index in evidence:
                valid = type(frame_index) is int and any(
                    chunk["node_id"] == node and chunk["first_frame_index"] <= frame_index <= chunk["last_frame_index"]
                    for chunk in chunks
                )
                if not valid:
                    reader.error("annotations", "reviewed frame does not belong to the rated node")
        visual.update(
            status="human_rated" if len(errors) == annotation_errors_before else "invalid",
            source=str(annotation_path), reviewer=data.get("reviewer"),
            rated=len(ratings), successful=sum(item.get("visual_success") is True for item in ratings if isinstance(item, dict)),
            annotations=ratings,
        )
        if visual["status"] == "human_rated":
            visual["success_rate"] = visual["successful"] / visual["rated"]
    return visual


def analyze_recording(session_dir: str | Path, *, annotations: str | Path | None = None) -> dict[str, Any]:
    """Return a versioned report, including errors and partial metrics on failure.

    All times use recorder UTC unless explicitly named generation_ms. Qwen
    emission age is an observable lower bound, not the GPU's completion age.
    """
    root = Path(session_dir).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    try:
        errors.extend(validate_live_recording(root))
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        errors.append(f"recording validation failed: {exc}")
    reader = _Reader(root, errors)
    manifest = reader.read_json(root / "manifest.json", "manifest.json")
    if type(manifest.get("schema_version")) is not int or manifest.get("schema_version") != 1:
        reader.error("manifest", "schema_version must be 1")
    started = reader.timestamp(manifest.get("started_at"), "manifest.started_at")
    finished = reader.timestamp(manifest.get("finished_at"), "manifest.finished_at")
    if started is not None and finished is not None and finished < started:
        reader.error("manifest", "finished_at precedes started_at")

    inputs = reader.jsonl("inputs.jsonl")
    for index, (row, label, _) in enumerate(inputs):
        if row.get("sequence") != index:
            reader.error(label, "input sequence is not consecutive from zero")
        reader.object(row.get("message"), label + ".message")
    if len(inputs) != manifest.get("input_records"):
        reader.error("inputs.jsonl", "record count differs from manifest")

    stream = reader.jsonl("stream.jsonl")
    controls = reader.jsonl("controls.jsonl")
    qwen = reader.jsonl("qwen_calls.jsonl", optional=True)
    for records in (inputs, stream, controls, qwen):
        previous = None
        for _, label, at in records:
            if at is not None:
                if previous is not None and at < previous:
                    reader.error(label, "recorded_at moves backwards within the artifact")
                if (started is not None and at < started) or (finished is not None and at > finished):
                    reader.error(label, "recorded_at is outside the session interval")
                previous = at
    timeline: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    frame_hashes: dict[int, set[str]] = {}
    next_frame = 0
    known_nodes = set()
    visits: list[dict[str, Any]] = []

    def event(kind, at, **values):
        timeline.append({
            "kind": kind,
            "recorded_at": datetime.fromtimestamp(at, timezone.utc).isoformat() if at is not None else None,
            "elapsed_ms": round((at - started) * 1000, 3) if at is not None and started is not None else None,
            **values,
        })

    for expected_chunk, (row, label, at) in enumerate(stream):
        chunk_id = reader.number(row.get("chunk_id"), label + ".chunk_id", integer=True)
        chunk_ms = reader.number(row.get("chunk_ms"), label + ".chunk_ms")
        if chunk_id != expected_chunk:
            reader.error(label, "chunk ids are not consecutive from zero")
        frames = row.get("frames")
        if not isinstance(frames, list) or not frames:
            reader.error(label, "frames must be a non-empty array")
            frames = []
        payload_path = reader.path(row.get("payload_path"), label + ".payload_path")
        payload = reader.read_json(payload_path, label + ".payload")
        if payload_path is not None and payload_path.is_file():
            wire_bytes = payload_path.read_bytes()
            if hashlib.sha256(wire_bytes).hexdigest() != row.get("payload_sha256"):
                reader.error(label, "payload hash differs from stream record")
            if len(wire_bytes) != row.get("payload_bytes"):
                reader.error(label, "payload byte count differs from stream record")
        if payload.get("chunk_id") != chunk_id or payload.get("story") != row.get("story"):
            reader.error(label, "wire chunk/story differs from stream record")
        wire_ms = reader.number(payload.get("chunk_ms"), label + ".payload.chunk_ms")
        if chunk_ms is not None and wire_ms is not None and abs(wire_ms - chunk_ms) > .501:
            reader.error(label, "wire chunk_ms differs from stream record")
        wire_frames = payload.get("frames")
        if not isinstance(wire_frames, list) or len(wire_frames) != len(frames):
            reader.error(label, "wire frame count differs from stream record")
            wire_frames = []
        first_frame = next_frame
        for frame_index, raw_frame in enumerate(frames):
            frame = reader.object(raw_frame, label + ".frames[]")
            if frame.get("index") != next_frame:
                reader.error(label, "frame indices are not consecutive from zero")
            next_frame += 1
            path = reader.path(frame.get("path"), label + ".frames[].path")
            try:
                image_bytes = path.read_bytes() if path is not None else b""
            except OSError as exc:
                reader.error(label, str(exc))
                continue
            digest = hashlib.sha256(image_bytes).hexdigest()
            if frame.get("sha256") != digest or frame.get("bytes") != len(image_bytes):
                reader.error(label, "frame hash/bytes differ from stream record")
            if chunk_id is not None:
                frame_hashes.setdefault(chunk_id, set()).add(digest)
            if frame_index < len(wire_frames):
                try:
                    decoded = base64.b64decode(wire_frames[frame_index], validate=True)
                    if decoded != image_bytes:
                        reader.error(label, "wire JPEG differs from recorded frame")
                except (ValueError, TypeError) as exc:
                    reader.error(label, f"invalid wire base64: {exc}")
        story_raw = row.get("story")
        story = reader.object(story_raw, label + ".story") if story_raw is not None else {}
        node = reader.string(story.get("current_node_id"), label + ".story.current_node_id") if story else None
        revision = story.get("revision")
        if node is not None:
            known_nodes.add(node)
        chunk = {
            "chunk_id": chunk_id, "recorded_at_epoch": at,
            "node_id": node, "revision": revision,
            "frame_count": len(frames), "generation_ms": chunk_ms,
            "first_frame_index": first_frame, "last_frame_index": next_frame - 1,
        }
        chunks.append(chunk)
        event("frames", at, **{key: value for key, value in chunk.items() if key != "recorded_at_epoch"})
        if not visits or (visits[-1]["node_id"], visits[-1]["revision"]) != (node, revision):
            if visits:
                visits[-1]["end_epoch"] = at
            visits.append({
                "node_id": node, "revision": revision, "first_chunk": chunk_id,
                "last_chunk": chunk_id, "chunk_count": 0, "frame_count": 0,
                "generation_ms": 0, "start_epoch": at, "end_epoch": finished,
            })
        visit = visits[-1]
        visit["last_chunk"] = chunk_id
        visit["chunk_count"] += 1
        visit["frame_count"] += len(frames)
        visit["generation_ms"] += chunk_ms or 0
    if next_frame != manifest.get("output_frames"):
        reader.error("stream.jsonl", "frame count differs from manifest")
    for visit in visits:
        begin, end = visit.pop("start_epoch"), visit.pop("end_epoch")
        visit["emitted_dwell_ms"] = round((end - begin) * 1000, 3) if begin is not None and end is not None and end >= begin else None
        visit["generation_ms"] = round(visit["generation_ms"], 3)
        if visit["emitted_dwell_ms"] is None:
            warnings.append("a node visit has unmeasured emitted dwell because timestamps are missing or reversed")

    statuses, rejection_codes, rejection_reasons, director_sources = Counter(), Counter(), Counter(), Counter()
    applications: dict[str, list[dict[str, Any]]] = {}
    submissions: dict[str, dict[str, Any]] = {}
    stage_counts = Counter()
    episodes: list[dict[str, Any]] = []
    attempts: Counter = Counter()
    active_episode = None
    visit_index = 0
    for row, label, at in controls:
        kind = reader.string(row.get("kind"), label + ".kind")
        if kind == "director_result":
            source = reader.string(row.get("source"), label + ".source")
            director_sources[source or "invalid"] += 1
            if row.get("request_id") is not None:
                request_id = reader.string(row["request_id"], label + ".request_id")
                if request_id:
                    submissions[request_id] = row
            event(kind, at, **{key: row.get(key) for key in (
                "request_id", "source", "reason", "node_id", "based_on_chunk", "edge_id",
            )})
        elif kind == "story_control":
            status = reader.string(row.get("status"), label + ".status")
            code = reader.string(row.get("code"), label + ".code")
            request_id = reader.string(row.get("request_id"), label + ".request_id")
            row["source_node_id"] = reader.string(row.get("source_node_id"), label + ".source_node_id")
            for field in ("source_node_id", "target_node_id", "edge_id"):
                if row.get(field) is not None:
                    row[field] = reader.string(row[field], label + "." + field)
            statuses[status or "invalid"] += 1
            if status not in {"applied", "rejected", "deferred", "staged", "held", "expired"}:
                reader.error(label, "unknown story control status")
            if status == "rejected":
                rejection_codes[code or "invalid"] += 1
                rejection_reasons[str(row.get("reason", ""))] += 1
            if request_id:
                applications.setdefault(request_id, []).append(row)
            boundary = row.get("applied_before_chunk")
            if boundary is not None:
                reader.number(boundary, label + ".applied_before_chunk", integer=True)
            event(kind, at, **{key: row.get(key) for key in (
                "request_id", "status", "code", "reason", "source_node_id", "target_node_id",
                "edge_id", "applied_before_chunk", "intent", "lead_in_stage",
            )})
            if code == "lead_in_started":
                key = (visit_index, row.get("source_node_id"), row.get("edge_id"))
                attempts[key] += 1
                stage_counts["starts"] += 1
                stage_counts["retries"] += int(attempts[key] > 1)
                if active_episode is not None:
                    reader.error(label, "new lead-in start while prior episode is unresolved")
                active_episode = {
                    "source_node_id": row.get("source_node_id"), "edge_id": row.get("edge_id"),
                    "request_id": request_id, "attempt_in_visit": attempts[key],
                    "start_chunk": boundary, "end_chunk": None, "advances": 0,
                    "outcome": "unresolved",
                }
                episodes.append(active_episode)
            elif code in {"lead_in_advanced", "lead_in_timeout"}:
                stage_counts["advances" if code == "lead_in_advanced" else "timeouts"] += 1
                if active_episode is None or active_episode["edge_id"] != row.get("edge_id"):
                    reader.error(label, "lead-in advance/timeout has no matching start")
                elif code == "lead_in_advanced":
                    active_episode["advances"] += 1
                else:
                    active_episode.update(outcome="timeout", end_chunk=boundary)
                    active_episode = None
            if status == "applied":
                if active_episode is not None:
                    if active_episode["edge_id"] == row.get("edge_id"):
                        active_episode.update(outcome="committed", end_chunk=boundary)
                    else:
                        reader.error(label, "commit does not match active lead-in edge")
                    active_episode = None
                visit_index += 1
        else:
            warnings.append(f"{label}: unrecognized control kind {kind!r}")

    call_statuses, decisions = Counter(), Counter()
    calls = []
    seen_requests = set()
    latencies, emitted_ages, apply_ages = [], [], []
    for row, label, at in qwen:
        request_id = reader.string(row.get("request_id"), label + ".request_id")
        if request_id in seen_requests:
            reader.error(label, "duplicate Qwen request_id")
        seen_requests.add(request_id)
        based = reader.number(row.get("based_on_chunk"), label + ".based_on_chunk", integer=True)
        latency = reader.number(row.get("latency_ms"), label + ".latency_ms")
        status = reader.string(row.get("status"), label + ".status")
        call_statuses[status or "invalid"] += 1
        if status not in {"passed", "response_error", "provider_error"}:
            reader.error(label, "unknown Qwen audit status")
        parsed = reader.object(row.get("parsed_response"), label + ".parsed_response") if status == "passed" else {}
        decision = None
        if status == "passed":
            decision = reader.string(parsed.get("decision"), label + ".parsed_response.decision")
            if decision not in {"no_event", "stage_edge", "commit_edge", "propose_edge"}:
                reader.error(label, "unknown parsed Qwen decision")
            decisions[decision or "invalid"] += 1
        keyframes = row.get("keyframes")
        if not isinstance(keyframes, list) or not keyframes:
            reader.error(label, "Qwen keyframes must be a non-empty array")
            keyframes = []
        for raw_frame in keyframes:
            frame = reader.object(raw_frame, label + ".keyframes[]")
            chunk = reader.number(frame.get("chunk_id"), label + ".keyframes[].chunk_id", integer=True)
            digest = reader.string(frame.get("sha256"), label + ".keyframes[].sha256")
            if chunk is not None and (based is None or chunk > based or digest not in frame_hashes.get(chunk, set())):
                reader.error(label, "Qwen keyframe does not match recorded evidence")
        emitted = [chunk["chunk_id"] for chunk in chunks if chunk["recorded_at_epoch"] is not None and at is not None and chunk["recorded_at_epoch"] <= at and chunk["chunk_id"] is not None]
        age = max(emitted) - based if emitted and based is not None else None
        if age is not None and age >= 0:
            emitted_ages.append(age)
        else:
            age = None
        control_results = applications.get(request_id, [])
        observed_apply_ages = [result["applied_before_chunk"] - based for result in control_results if based is not None and isinstance(result.get("applied_before_chunk"), int)]
        apply_ages.extend(observed_apply_ages)
        if latency is not None:
            latencies.append(latency)
        call = {
            "request_id": request_id, "status": status, "decision": decision,
            "based_on_chunk": based, "latency_ms": latency,
            "emitted_chunk_age_at_audit": age,
            "age_at_control_boundary_chunks": observed_apply_ages or None,
            "control_statuses": [result.get("status") for result in control_results],
        }
        calls.append(call)
        event("qwen", at, **call)

    visual = _visual_assessment(reader, annotations, root.name, chunks)
    if not qwen:
        warnings.append("no Qwen audit calls; latency and evidence-age metrics are unmeasured")
    if active_episode is not None:
        warnings.append("recording ended with an unresolved lead-in; visual outcome is unmeasured")
    if statuses.get("rejected"):
        warnings.append("rejected ControlResult has no boundary chunk in the recorder contract; exact rejection age is unmeasured")
    timeline.sort(key=lambda item: (item["elapsed_ms"] is None, item["elapsed_ms"] or 0))
    return {
        "schema_version": 1, "source_format": "durable_recording",
        "status": "invalid" if errors else "valid",
        "session_dir": str(root), "session_id": root.name,
        "errors": list(dict.fromkeys(errors)), "warnings": list(dict.fromkeys(warnings)),
        "metadata": manifest.get("metadata", {}),
        "summary": {
            "chunks": len(chunks), "frames": next_frame, "input_records": len(inputs),
            "generation_ms": round(sum(chunk["generation_ms"] or 0 for chunk in chunks), 3),
            "recorded_duration_ms": round((finished - started) * 1000, 3) if finished is not None and started is not None else None,
            "node_visits": len(visits), "unique_nodes": len(known_nodes),
            "accepted_transitions": statuses.get("applied", 0),
            "rejected_proposals": statuses.get("rejected", 0),
        },
        "controls": {
            "by_status": dict(statuses), "rejected_by_code": dict(rejection_codes),
            "rejected_by_reason": dict(rejection_reasons), "director_by_source": dict(director_sources),
            "stale_rejections": sum(count for code, count in rejection_codes.items() if code in {"stale_node", "stale_evidence", "stale_context", "stale_scene_evidence"}),
            "dropped_proposals": sum(bool(row.get("dropped_request_id")) for row in submissions.values()),
        },
        "lead_in": {**{key: stage_counts[key] for key in ("starts", "advances", "timeouts", "retries")}, "episodes": episodes},
        "qwen": {
            "calls": len(calls), "by_status": dict(call_statuses), "by_decision": dict(decisions),
            "latency_ms": _stats(latencies), "emitted_chunk_age_at_audit": _stats(emitted_ages),
            "age_at_control_boundary_chunks": _stats(apply_ages), "call_details": calls,
        },
        "node_visits": visits, "timeline": timeline, "visual_success": visual,
    }


def analyze_benchmark(result_dir: str | Path, *, annotations: str | Path | None = None) -> dict[str, Any]:
    """Analyze lingbot_long_prompt_only_bench artifacts, including copied runs.

    This format has video hashes but no full audit checksum index. A scheduled
    prompt update is neither a controller commit nor a semantic visual verdict.
    """
    root = Path(result_dir).resolve()
    errors: list[str] = []
    warnings = [
        "benchmark integrity checks video hashes and artifact structure; chunks/stills have no recorded checksum index",
        "raw_frame_bytes_sha256 cannot be recomputed from lossy MP4 or selected stills",
        "director proposals, stage retries/timeouts and Qwen metrics are not applicable to the fixed schedule benchmark",
        "prompt application and cheap diagnostic flags do not measure semantic visual success",
    ]
    reader = _Reader(root, errors)
    summary = reader.read_json(root / "summary.json", "summary.json")
    if type(summary.get("schema_version")) is not int or summary.get("schema_version") != 1:
        reader.error("summary", "schema_version must be 1")
    overall = reader.object(summary.get("run"), "summary.run")
    if overall.get("status") != "passed":
        reader.error("summary.run", "benchmark did not finish with status passed")
    source_runs = reader.object(summary.get("runs"), "summary.runs")
    if not source_runs:
        reader.error("summary.runs", "no runs recorded")
    experiment = reader.object(summary.get("experiment"), "summary.experiment")
    matrix_run = None
    matrix_path = root / "experiment_run.json"
    if matrix_path.exists():
        wrapper = reader.read_json(matrix_path, "experiment_run.json")
        if type(wrapper.get("schema_version")) is not int or wrapper.get("schema_version") != 1:
            reader.error("experiment_run", "schema_version must be 1")
        run_id = reader.string(wrapper.get("run_id"), "experiment_run.run_id")
        if wrapper.get("status") != "completed":
            reader.error("experiment_run", f"matrix run did not complete: {wrapper.get('status')}")
        expected = wrapper.get("expected_output_size")
        if not isinstance(expected, list) or len(expected) != 2 or any(type(value) is not int or value <= 0 for value in expected):
            reader.error("experiment_run", "expected_output_size must contain positive integer width/height")
        observed = reader.object(summary.get("input"), "summary.input").get("actual_output_size")
        if observed != expected:
            reader.error("experiment_run", "actual output size differs from the frozen matrix expectation")
        matrix_run = {
            "run_id": run_id, "status": wrapper.get("status"),
            "plan_sha256": wrapper.get("plan_sha256"),
            "expected_output_size": expected, "actual_output_size": observed,
        }
    runs, all_chunks, visits, timeline = {}, [], [], []
    total_frames, total_ms = 0, 0.0
    for name, raw_run in source_runs.items():
        run = reader.object(raw_run, f"runs.{name}")
        if name in {".", ".."} or "/" in name or "\\" in name:
            reader.error("summary.runs", "invalid run name")
            continue
        run_dir = root / name if experiment.get("comparison_timeline") is not None else root
        if not run_dir.resolve().is_relative_to(root):
            reader.error(f"runs.{name}", "run directory leaves result directory")
            continue

        def artifact(value, fallback, label):
            # Run summaries contain original absolute GPU paths. Preserve their
            # known relative layout when the entire result directory is copied.
            relative = None
            if isinstance(value, str) and value:
                original = Path(value)
                if original.is_absolute() and original.is_relative_to(root):
                    relative = original.relative_to(root)
                elif not original.is_absolute():
                    relative = original
            candidate = reader.path(str(relative), label) if relative is not None else reader.path(str(fallback.relative_to(root)), label)
            if candidate is not None and (not candidate.is_file() or candidate.stat().st_size == 0):
                reader.error(label, "missing or empty artifact")
            return candidate

        chunk_path = artifact(run.get("chunks_jsonl"), run_dir / "chunks.jsonl", f"runs.{name}.chunks_jsonl")
        video_name = f"{name}.mp4" if experiment.get("comparison_timeline") is not None else "prompt_only_long.mp4"
        video = artifact(run.get("video"), run_dir / video_name, f"runs.{name}.video")
        if video is not None and video.is_file():
            from .recording_validation import sha256_file
            if sha256_file(video) != run.get("output_sha256"):
                reader.error(f"runs.{name}.video", "video hash differs from summary")
        if run.get("status") != "passed":
            reader.error(f"runs.{name}", "run did not finish with status passed")
        records = reader.jsonl(str(chunk_path.relative_to(root)), timestamps=False) if chunk_path is not None else []
        expected_frame = 0
        run_ms = 0.0
        run_chunks = []
        diagnostic_flags = Counter()
        schedule = run.get("timeline")
        if not isinstance(schedule, list) or not schedule:
            reader.error(f"runs.{name}.timeline", "expected a non-empty schedule")
            schedule = []
        for index, (record, label, _) in enumerate(records):
            chunk = reader.number(record.get("chunk_id"), label + ".chunk_id", integer=True)
            frames = reader.number(record.get("frame_count"), label + ".frame_count", integer=True)
            first = reader.number(record.get("first_frame"), label + ".first_frame", integer=True)
            seconds = reader.number(record.get("chunk_seconds"), label + ".chunk_seconds")
            scene = reader.string(record.get("scene"), label + ".scene")
            if chunk != index or first != expected_frame or not frames:
                reader.error(label, "chunk/frame sequence is incomplete")
            row = {"run_id": name, "chunk_id": chunk, "node_id": f"{name}:{scene}",
                   "scene": scene, "first_frame_index": expected_frame,
                   "last_frame_index": expected_frame + (frames or 0) - 1,
                   "frame_count": frames, "generation_ms": (seconds or 0) * 1000}
            run_chunks.append(row)
            all_chunks.append(row)
            expected_frame += frames or 0
            run_ms += (seconds or 0) * 1000
            diagnostics = reader.object(record.get("diagnostics"), label + ".diagnostics")
            flags = diagnostics.get("diagnostic_flags")
            if not isinstance(flags, list) or any(not isinstance(flag, str) for flag in flags):
                reader.error(label, "diagnostic_flags must be an array of strings")
            else:
                diagnostic_flags.update(flags)
            timeline.append({"kind": "frames", "recorded_at": None, "elapsed_ms": None, **row})
            if not visits or visits[-1]["node_id"] != row["node_id"]:
                visits.append({"run_id": name, "node_id": row["node_id"], "revision": None,
                               "first_chunk": chunk, "last_chunk": chunk, "chunk_count": 0,
                               "frame_count": 0, "generation_ms": 0.0, "emitted_dwell_ms": None})
            visits[-1]["last_chunk"] = chunk
            visits[-1]["chunk_count"] += 1
            visits[-1]["frame_count"] += frames or 0
            visits[-1]["generation_ms"] += row["generation_ms"]
        if len(records) != run.get("completed_chunks") or expected_frame != run.get("output_frames"):
            reader.error(f"runs.{name}", "chunk/frame count differs from summary")
        if expected_frame != experiment.get("output_frames"):
            reader.error(f"runs.{name}", "output frame count differs from planned experiment")
        updates = run.get("prompt_updates")
        if not isinstance(updates, list):
            reader.error(f"runs.{name}.prompt_updates", "expected an array")
            updates = []
        for index, raw_cue in enumerate(schedule):
            cue = reader.object(raw_cue, f"runs.{name}.timeline[{index}]")
            switch = reader.number(cue.get("switch_chunk"), "timeline.switch_chunk", integer=True)
            cue_name = reader.string(cue.get("name"), "timeline.name")
            if index and not any(isinstance(update, dict) and update.get("scene") == cue_name and update.get("chunk") == switch for update in updates):
                reader.error(f"runs.{name}", f"scheduled cue has no prompt update: {cue_name}")
            if switch is not None and (switch >= len(run_chunks) or run_chunks[switch]["scene"] != cue_name):
                reader.error(f"runs.{name}", "scheduled cue does not match chunk scene")
        for raw_update in updates:
            update = reader.object(raw_update, f"runs.{name}.prompt_updates[]")
            update_kind = "sink_reanchor" if "sink_reanchor" in update else "prompt_update"
            if update_kind == "sink_reanchor":
                reader.object(update["sink_reanchor"], f"runs.{name}.prompt_updates[].sink_reanchor")
            timeline.append({**update, "cue_kind": update.get("kind"), "kind": update_kind,
                             "recorded_at": None, "elapsed_ms": None, "run_id": name})
        stills = run.get("saved_stills")
        if not isinstance(stills, list) or not stills:
            reader.error(f"runs.{name}.saved_stills", "no review stills recorded")
            stills = []
        for raw_still in stills:
            still = reader.object(raw_still, f"runs.{name}.saved_stills[]")
            filename = Path(still["path"]).name if isinstance(still.get("path"), str) else "missing.png"
            artifact(still.get("path"), run_dir / "timeline_stills" / filename, "saved_stills.path")
            frame = reader.number(still.get("frame"), "saved_stills.frame", integer=True)
            if frame is not None and frame >= expected_frame:
                reader.error("saved_stills", "review frame exceeds output frame count")
        runs[name] = {"status": run.get("status"), "chunks": len(records), "frames": expected_frame,
                      "generation_ms": round(run_ms, 3), "schedule": schedule, "prompt_updates": updates,
                      "diagnostic_flags": dict(diagnostic_flags), "saved_stills": stills,
                      "peak_gpu_allocated_gib": run.get("peak_gpu_allocated_gib"),
                      "effective_model_fps": run.get("effective_model_fps")}
        total_frames += expected_frame
        total_ms += run_ms
    visual = _visual_assessment(reader, annotations, root.name, all_chunks)
    return {
        "schema_version": 1, "source_format": "prompt_benchmark", "status": "invalid" if errors else "valid",
        "session_id": root.name, "session_dir": str(root), "errors": list(dict.fromkeys(errors)), "warnings": warnings,
        "metadata": summary.get("arguments", {}), "matrix_run": matrix_run, "runs": runs,
        "summary": {"chunks": len(all_chunks), "frames": total_frames, "input_records": None,
                    "generation_ms": round(total_ms, 3), "recorded_duration_ms": None,
                    "node_visits": len(visits), "unique_nodes": len({chunk["node_id"] for chunk in all_chunks}),
                    "accepted_transitions": None, "rejected_proposals": None},
        "controls": {"status": "not_applicable", "rejected_by_code": {}},
        "lead_in": {"status": "not_applicable", "starts": None, "advances": None, "timeouts": None, "retries": None},
        "qwen": {"status": "not_applicable", "calls": 0, "latency_ms": _stats([])},
        "node_visits": visits, "timeline": timeline, "visual_success": visual,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Readable companion to the complete JSON timeline."""
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ") if value is not None else "unmeasured"
    summary = report["summary"]
    lines = [
        "# Story recording analysis", "", f"Session: `{report['session_id']}`",
        f"Integrity: **{report['status']}**", "",
        f"Chunks: {summary['chunks']}; frames: {summary['frames']}; "
        f"accepted state transitions: {cell(summary['accepted_transitions'])}; rejected proposals: {cell(summary['rejected_proposals'])}.",
        "", "Accepted transitions measure controller state, not visual success.",
        f"Visual success: **{report['visual_success']['status']}**; "
        f"human-rated success rate: {cell(report['visual_success']['success_rate'])}.", "",
        "## Lead-in", "",
        " | ".join(f"{name}: {cell(report['lead_in'][name])}" for name in ("starts", "advances", "timeouts", "retries")),
        "", "## Qwen", "",
        f"Calls: {report['qwen']['calls']}; latency p50/p95 (ms): "
        f"{cell(report['qwen']['latency_ms']['p50'])} / {cell(report['qwen']['latency_ms']['p95'])}.",
        "Evidence age at audit uses the latest emitted chunk and is a lower bound on generation progress.",
        "", "## Node visits", "",
        "| Node | First/last chunk | Frames | Generation ms | Emitted dwell ms |",
        "| --- | --- | --- | --- | --- |",
    ]
    if report.get("source_format") == "prompt_benchmark":
        lines.insert(6, "Fixed schedule benchmark: director/control/Qwen metrics are **not applicable**.")
    for visit in report["node_visits"]:
        lines.append(f"| {cell(visit['node_id'])} | {visit['first_chunk']} / {visit['last_chunk']} | {visit['frame_count']} | {visit['generation_ms']} | {cell(visit['emitted_dwell_ms'])} |")
    lines.extend(["", "Emitted dwell includes encoding/queue timing; it is not display time or GPU-only residence.", "", "## Control rejection codes", ""])
    lines.extend(f"- {cell(code)}: {count}" for code, count in report["controls"]["rejected_by_code"].items())
    if not report["controls"]["rejected_by_code"]:
        lines.append("None recorded.")
    for title, key in (("Errors", "errors"), ("Limitations / warnings", "warnings")):
        if report[key]:
            lines.extend(["", f"## {title}", ""])
            lines.extend(f"- {cell(message)}" for message in report[key])
    lines.extend(["", "The JSON report contains the full frame/control/Qwen timeline.", ""])
    return "\n".join(lines)
