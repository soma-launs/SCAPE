"""Durable gateway state: sessions, their world snapshots, Qwen calls and
authored lead-in cues.

SQLite in WAL mode on the gateway's own disk. The gateway is a single
process that also holds every live WebSocket, so a local database matches
its failure domain; the schema is plain SQL so it can move to Postgres if the
gateway is ever scaled out behind sticky routing.

The in-memory `SessionManager` stays authoritative for live sessions; this
store is write-through for restarts, audit and billing queries.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    pod_id TEXT,
    world_title TEXT,
    story_id TEXT,
    scene_count INTEGER,
    bundle_key TEXT,
    bundle_sha256 TEXT,
    error_code TEXT,
    error_message TEXT,
    end_reason TEXT,
    ready_seconds REAL,
    events_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS sessions_owner_created ON sessions(owner, created_at);
CREATE INDEX IF NOT EXISTS sessions_state ON sessions(state);
CREATE TABLE IF NOT EXISTS qwen_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    at REAL NOT NULL,
    latency_ms INTEGER,
    decision TEXT,
    edge_id TEXT,
    confidence REAL,
    error TEXT,
    audit_json TEXT
);
CREATE INDEX IF NOT EXISTS qwen_calls_session ON qwen_calls(session_id, at);
CREATE TABLE IF NOT EXISTS lead_in_cache (
    key TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    cues_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS recordings (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    session_id TEXT NOT NULL,
    world_title TEXT,
    storage_key TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    seconds REAL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS recordings_owner ON recordings(owner, created_at);
"""

TERMINAL_STATES = ("ended", "failed")


class SessionStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def save(self, row: Mapping[str, Any]) -> None:
        columns = (
            "id", "owner", "state", "created_at", "updated_at", "pod_id", "world_title",
            "story_id", "scene_count", "bundle_key", "bundle_sha256", "error_code",
            "error_message", "end_reason", "ready_seconds", "events_json",
        )
        values = [row.get(c) for c in columns]
        updates = ", ".join(f"{c}=excluded.{c}" for c in columns[1:])
        with self._lock:
            self._conn.execute(
                f"INSERT INTO sessions ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))}) "
                f"ON CONFLICT(id) DO UPDATE SET {updates}",
                values,
            )

    def get(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return self._decode(row) if row else None

    def list_for_owner(self, owner: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions WHERE owner=? ORDER BY created_at DESC LIMIT ?",
                (owner, int(limit)),
            ).fetchall()
        return [self._decode(r) for r in rows]

    def interrupt_unfinished(self, reason: str = "gateway_restarted") -> list[dict[str, Any]]:
        """Mark sessions a previous process left open; return what was open.

        Their pods keep the `scape-gw-` prefix, so the startup orphan sweep
        terminates them; nothing here needs a pod id to be correct.
        """

        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM sessions WHERE state NOT IN {TERMINAL_STATES}"
            ).fetchall()
            self._conn.execute(
                f"UPDATE sessions SET state='failed', error_code=?, error_message=?, updated_at=? "
                f"WHERE state NOT IN {TERMINAL_STATES}",
                (reason, "the gateway restarted while this session was active", now),
            )
        return [self._decode(r) for r in rows]

    def record_qwen_call(
        self,
        session_id: str,
        *,
        latency_ms: int | None,
        decision: str | None,
        edge_id: str | None,
        confidence: float | None,
        error: str | None,
        audit: Mapping[str, Any] | None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO qwen_calls (session_id, at, latency_ms, decision, edge_id, confidence, error, audit_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, time.time(), latency_ms, decision, edge_id, confidence, error,
                 json.dumps(audit, ensure_ascii=False, default=str) if audit is not None else None),
            )

    def qwen_call_count(self, session_id: str) -> int:
        with self._lock:
            return int(self._conn.execute(
                "SELECT COUNT(*) FROM qwen_calls WHERE session_id=?", (session_id,)
            ).fetchone()[0])

    def get_lead_ins(self, key: str) -> str | None:
        """Authored lead-in cues for a world (JSON), keyed by lead_ins.world_key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT cues_json FROM lead_in_cache WHERE key=?", (key,)
            ).fetchone()
        return row[0] if row else None

    def put_lead_ins(self, key: str, cues_json: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO lead_in_cache (key, created_at, cues_json) VALUES (?, ?, ?)",
                (key, time.time(), cues_json),
            )

    # -- play recordings -------------------------------------------------------

    def add_recording(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO recordings (id, owner, session_id, world_title, storage_key, bytes, "
                "seconds, created_at) VALUES (:id, :owner, :session_id, :world_title, "
                ":storage_key, :bytes, :seconds, :created_at)", dict(row))

    def list_recordings(self, owner: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM recordings WHERE owner=? ORDER BY created_at DESC LIMIT ?",
                (owner, limit)).fetchall()
        return [dict(r) for r in rows]

    def get_recording(self, owner: str, recording_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM recordings WHERE id=? AND owner=?", (recording_id, owner)).fetchone()
        return dict(row) if row else None

    def delete_recording(self, owner: str, recording_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM recordings WHERE id=? AND owner=?", (recording_id, owner))
        return cursor.rowcount > 0

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["events"] = json.loads(data.pop("events_json") or "[]")
        return data

    def iter_all(self) -> Iterable[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sessions ORDER BY created_at").fetchall()
        return [self._decode(r) for r in rows]
