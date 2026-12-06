"""Durable, append-first recording for interactive StoryGraph experiments."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DurableSessionRecorder:
    """Persist every live input and emitted frame before treating it as sent.

    JPEGs and JSONL records are individually durable. MP4 is a convenience
    artifact finalized on clean disconnect; the JPEG sequence remains the
    crash-safe source of truth if ffmpeg or the process is interrupted.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        fps: int,
        metadata: Mapping[str, Any],
        write_video: bool = True,
    ) -> None:
        if fps <= 0:
            raise ValueError("recording fps must be positive")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.session_dir = Path(root).resolve() / f"session-{stamp}"
        self.frames_dir = self.session_dir / "frames"
        self.wire_dir = self.session_dir / "wire"
        self.frames_dir.mkdir(parents=True, exist_ok=False)
        self.wire_dir.mkdir(parents=True, exist_ok=False)
        self.fps = fps
        self.write_video = write_video
        self._lock = threading.RLock()
        self._input_index = 0
        self._frame_index = 0
        self._closed = False
        self._video_writer = None
        self._manifest = {
            "schema_version": 1,
            "status": "running",
            "started_at": utc_now(),
            "fps": fps if write_video else None,
            "video_enabled": write_video,
            "artifacts": {
                "frames": "frames",
                "wire_payloads": "wire",
                "inputs": "inputs.jsonl",
                "stream": "stream.jsonl",
                "controls": "controls.jsonl",
                "qwen_calls": "qwen_calls.jsonl",
                "server_log": "server.log",
                "checksums": "checksums.sha256",
            },
            "metadata": dict(metadata),
        }
        if write_video:
            self._manifest["artifacts"]["video"] = "play.mp4"
        self._write_manifest()

    @property
    def server_log_path(self) -> Path:
        return self.session_dir / "server.log"

    def _write_manifest(self) -> None:
        path = self.session_dir / "manifest.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(
                self._manifest,
                ensure_ascii=False,
                indent=2,
                default=_jsonable,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def _append_jsonl(self, name: str, record: Mapping[str, Any]) -> None:
        # Callers hold _lock, including close(). A late WebSocket input or
        # director result must not change artifacts after checksums are sealed.
        if self._closed:
            raise RuntimeError("cannot record after close")
        path = self.session_dir / name
        payload = json.dumps(
            dict(record),
            ensure_ascii=False,
            separators=(",", ":"),
            default=_jsonable,
        )
        with path.open("a", encoding="utf-8") as output:
            output.write(payload + "\n")
            output.flush()
            os.fsync(output.fileno())

    def record_input(self, message: Mapping[str, Any]) -> None:
        with self._lock:
            self._append_jsonl(
                "inputs.jsonl",
                {
                    "sequence": self._input_index,
                    "recorded_at": utc_now(),
                    "message": dict(message),
                },
            )
            self._input_index += 1

    def record_control(self, kind: str, record: Mapping[str, Any]) -> None:
        with self._lock:
            self._append_jsonl(
                "controls.jsonl",
                {"recorded_at": utc_now(), "kind": kind, **dict(record)},
            )

    def record_qwen(self, record: Mapping[str, Any]) -> None:
        with self._lock:
            self._append_jsonl(
                "qwen_calls.jsonl",
                {"recorded_at": utc_now(), **dict(record)},
            )

    def update_metadata(self, values: Mapping[str, Any]) -> None:
        """Persist runtime facts discovered after the recorder was created."""

        with self._lock:
            if self._closed:
                raise RuntimeError("cannot update metadata after close")
            self._manifest["metadata"].update(dict(values))
            self._write_manifest()

    def record_stream(
        self,
        *,
        chunk_id: int,
        chunk_ms: float,
        frames: Any,
        jpeg_frames: Sequence[bytes],
        story: Mapping[str, Any] | None,
        payload_text: str,
    ) -> None:
        if len(frames) != len(jpeg_frames):
            raise ValueError("raw/JPEG frame counts diverged")
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot record stream after close")
            wire_name = f"chunk_{chunk_id:08d}.json"
            wire_path = self.wire_dir / wire_name
            with wire_path.open("w", encoding="utf-8") as output:
                output.write(payload_text)
                output.flush()
                os.fsync(output.fileno())
            wire_bytes = payload_text.encode("utf-8")
            if self.write_video and self._video_writer is None:
                import imageio.v2 as imageio

                self._video_writer = imageio.get_writer(
                    self.session_dir / "play.mp4",
                    fps=self.fps,
                    codec="libx264",
                    quality=8,
                    macro_block_size=None,
                )
            frame_records = []
            for _, jpeg in zip(frames, jpeg_frames):
                name = f"frame_{self._frame_index:08d}.jpg"
                path = self.frames_dir / name
                path.write_bytes(jpeg)
                if self.write_video:
                    import io

                    import numpy as np
                    from PIL import Image

                    with Image.open(io.BytesIO(jpeg)) as image:
                        self._video_writer.append_data(
                            np.asarray(image.convert("RGB"))
                        )
                frame_records.append(
                    {
                        "index": self._frame_index,
                        "path": f"frames/{name}",
                        "bytes": len(jpeg),
                        "sha256": _sha256_bytes(jpeg),
                    }
                )
                self._frame_index += 1
            self._append_jsonl(
                "stream.jsonl",
                {
                    "recorded_at": utc_now(),
                    "chunk_id": chunk_id,
                    "chunk_ms": round(chunk_ms, 3),
                    "payload_path": f"wire/{wire_name}",
                    "payload_bytes": len(wire_bytes),
                    "payload_sha256": _sha256_bytes(wire_bytes),
                    "story": dict(story) if story is not None else None,
                    "frames": frame_records,
                },
            )

    def close(self, *, status: str, error: str | None = None) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._video_writer is not None:
                self._video_writer.close()
                self._video_writer = None
            self._manifest.update(
                {
                    "status": status,
                    "finished_at": utc_now(),
                    "input_records": self._input_index,
                    "output_frames": self._frame_index,
                    "error": error,
                }
            )
            self._write_manifest()
            checksum_path = self.session_dir / "checksums.sha256"
            lines = []
            for path in sorted(self.session_dir.rglob("*")):
                if not path.is_file() or path == checksum_path:
                    continue
                digest = _sha256_file(path)
                lines.append(f"{digest}  {path.relative_to(self.session_dir)}")
            checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
