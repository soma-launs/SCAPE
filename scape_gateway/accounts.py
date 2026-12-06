"""Users, login tokens and saved worlds.

Deliberately small: email + password accounts (scrypt), opaque bearer login
tokens stored only as SHA-256 hashes, and a per-user world library holding
scape-product-shaped exports. Signup can be invite-only so an open URL cannot
be used to start paid GPU sessions.

Owner strings tie everything together: a login resolves to `user:<id>`, a
service token resolves to its configured name (e.g. `product`). Sessions and
worlds are scoped to that owner.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS login_tokens (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS login_tokens_user ON login_tokens(user_id);
CREATE TABLE IF NOT EXISTS worlds (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    title TEXT NOT NULL,
    scene_count INTEGER NOT NULL,
    export_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS worlds_owner ON worlds(owner, updated_at);
CREATE TABLE IF NOT EXISTS world_music (
    world_id TEXT NOT NULL, owner TEXT NOT NULL, scene_id TEXT NOT NULL,
    audio BLOB NOT NULL, source TEXT NOT NULL, prompt TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (world_id, scene_id)
);
"""

EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}$")
MIN_PASSWORD = 8
TOKEN_TTL_SECONDS = 30 * 24 * 3600
MAX_WORLDS_PER_OWNER = 200

# scrypt parameters: ~16 MiB, tens of ms per hash on a t4g.small.
_N, _R, _P = 2 ** 14, 8, 1


class AccountError(ValueError):
    """Safe to show to the caller."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True)
class User:
    id: str
    email: str
    created_at: float

    @property
    def owner(self) -> str:
        return f"user:{self.id}"

    def to_public(self) -> dict[str, Any]:
        return {"id": self.id, "email": self.email, "created_at": self.created_at}


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    b64 = lambda raw: base64.b64encode(raw).decode("ascii")  # noqa: E731
    return f"scrypt${_N}${_R}${_P}${b64(salt)}${b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=base64.b64decode(salt),
                                n=int(n), r=int(r), p=int(p), dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Accounts:
    def __init__(self, path: str, *, signup_code: str | None = None, signup_open: bool = False):
        """signup_code: required invite code; signup_open: anyone may sign up.

        With neither, signup is closed (accounts must already exist).
        """

        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self.signup_code = signup_code or None
        self.signup_open = signup_open
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)

    # -- accounts ----------------------------------------------------------------

    @property
    def signup_mode(self) -> str:
        if self.signup_open:
            return "open"
        return "invite" if self.signup_code else "closed"

    def signup(self, email: str, password: str, invite_code: str | None = None) -> User:
        if self.signup_mode == "closed":
            raise AccountError("signup_closed", "signup is closed on this server", 403)
        if self.signup_mode == "invite" and not (
            invite_code and hmac.compare_digest(invite_code.strip(), self.signup_code)
        ):
            raise AccountError("invalid_invite", "invite code is missing or wrong", 403)
        email = (email or "").strip().lower()
        if not EMAIL_RE.match(email):
            raise AccountError("invalid_email", "enter a valid email address")
        if not isinstance(password, str) or len(password) < MIN_PASSWORD:
            raise AccountError("weak_password", f"password must be at least {MIN_PASSWORD} characters")
        user = User(id=secrets.token_hex(8), email=email, created_at=time.time())
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT INTO users (id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (user.id, user.email, hash_password(password), user.created_at),
                )
        except sqlite3.IntegrityError:
            raise AccountError("email_taken", "an account with this email already exists", 409)
        return user

    def login(self, email: str, password: str) -> tuple[User, str]:
        email = (email or "").strip().lower()
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        # Hash even for unknown emails so timing does not reveal which exist.
        stored = row["password_hash"] if row else hash_password("unused-dummy-password")
        if not verify_password(password or "", stored) or row is None:
            raise AccountError("invalid_credentials", "email or password is wrong", 401)
        user = User(row["id"], row["email"], row["created_at"])
        return user, self.issue_token(user)

    def issue_token(self, user: User) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO login_tokens (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (_token_hash(token), user.id, now, now + TOKEN_TTL_SECONDS),
            )
            self._conn.execute("DELETE FROM login_tokens WHERE expires_at < ?", (now,))
        return token

    def user_for_token(self, token: str) -> User | None:
        if not token:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT u.* FROM login_tokens t JOIN users u ON u.id = t.user_id "
                "WHERE t.token_hash=? AND t.expires_at > ?",
                (_token_hash(token), time.time()),
            ).fetchone()
        return User(row["id"], row["email"], row["created_at"]) if row else None

    def logout(self, token: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM login_tokens WHERE token_hash=?", (_token_hash(token),))

    # -- worlds ------------------------------------------------------------------

    def save_world(self, owner: str, export: Mapping[str, Any], *, title: str, scene_count: int,
                   world_id: str | None = None) -> dict[str, Any]:
        now = time.time()
        body = json.dumps(export, ensure_ascii=False)
        with self._lock:
            if world_id is None:
                count = self._conn.execute(
                    "SELECT COUNT(*) FROM worlds WHERE owner=?", (owner,)).fetchone()[0]
                if count >= MAX_WORLDS_PER_OWNER:
                    raise AccountError("world_limit", f"at most {MAX_WORLDS_PER_OWNER} worlds per account", 409)
                world_id = secrets.token_hex(8)
                self._conn.execute(
                    "INSERT INTO worlds (id, owner, title, scene_count, export_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (world_id, owner, title, scene_count, body, now, now),
                )
            else:
                updated = self._conn.execute(
                    "UPDATE worlds SET title=?, scene_count=?, export_json=?, updated_at=? "
                    "WHERE id=? AND owner=?",
                    (title, scene_count, body, now, world_id, owner),
                ).rowcount
                if not updated:
                    raise AccountError("world_not_found", "world not found", 404)
        return self.world_summary(owner, world_id)

    def list_worlds(self, owner: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, title, scene_count, created_at, updated_at FROM worlds "
                "WHERE owner=? ORDER BY updated_at DESC", (owner,)).fetchall()
        return [dict(r) for r in rows]

    def world_summary(self, owner: str, world_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title, scene_count, created_at, updated_at FROM worlds WHERE id=? AND owner=?",
                (world_id, owner)).fetchone()
        if row is None:
            raise AccountError("world_not_found", "world not found", 404)
        return dict(row)

    def load_world(self, owner: str, world_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM worlds WHERE id=? AND owner=?", (world_id, owner)).fetchone()
        if row is None:
            raise AccountError("world_not_found", "world not found", 404)
        data = dict(row)
        data["world"] = json.loads(data.pop("export_json"))
        data.pop("owner")
        return data

    def delete_world(self, owner: str, world_id: str) -> None:
        with self._lock:
            deleted = self._conn.execute(
                "DELETE FROM worlds WHERE id=? AND owner=?", (world_id, owner)).rowcount
            if deleted:
                self._conn.execute("DELETE FROM world_music WHERE world_id=? AND owner=?", (world_id, owner))
        if not deleted:
            raise AccountError("world_not_found", "world not found", 404)

    def list_music(self, owner: str, world_id: str) -> list[dict[str, Any]]:
        self.load_world(owner, world_id)
        with self._lock:
            rows = self._conn.execute(
                "SELECT scene_id, source, prompt, updated_at FROM world_music WHERE world_id=? AND owner=?",
                (world_id, owner)).fetchall()
        return [dict(row) for row in rows]

    def get_music(self, owner: str, world_id: str, scene_id: str) -> bytes:
        self.load_world(owner, world_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT audio FROM world_music WHERE world_id=? AND owner=? AND scene_id=?",
                (world_id, owner, scene_id)).fetchone()
        if row is None:
            raise AccountError("music_not_found", "music not found", 404)
        return row["audio"]

    def save_music(self, owner: str, world_id: str, scene_id: str, audio: bytes, *, source: str,
                   prompt: str = "") -> dict[str, Any]:
        world = self.load_world(owner, world_id)
        if scene_id not in world["world"]["graph"]["scenes"]:
            raise AccountError("scene_not_found", "scene not found", 404)
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO world_music (world_id,owner,scene_id,audio,source,prompt,updated_at) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(world_id,scene_id) DO UPDATE SET audio=excluded.audio,source=excluded.source,"
                "prompt=excluded.prompt,updated_at=excluded.updated_at",
                (world_id, owner, scene_id, audio, source, prompt, now))
        return {"scene_id": scene_id, "source": source, "prompt": prompt, "updated_at": now}

    def delete_music(self, owner: str, world_id: str, scene_id: str) -> None:
        self.load_world(owner, world_id)
        with self._lock:
            deleted = self._conn.execute(
                "DELETE FROM world_music WHERE world_id=? AND owner=? AND scene_id=?",
                (world_id, owner, scene_id)).rowcount
        if not deleted:
            raise AccountError("music_not_found", "music not found", 404)
