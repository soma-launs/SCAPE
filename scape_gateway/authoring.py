"""Durable story → graph → key images → saved world jobs for the product UI.

The graph generator is the same Muse-backed generator used by the CLI.
Seedream uses OpenRouter's current dedicated image API; no placeholder or
deterministic story fallback is used when a provider fails.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import secrets
import sqlite3
import time
import urllib.request
from typing import Any

from .accounts import AccountError, MAX_WORLDS_PER_OWNER
from .worlds import MAX_IMAGE_BYTES, convert_export, decode_data_url, normalize_image

log = logging.getLogger(__name__)
GRAPH_MODEL = "meta/muse-spark-1.3-contributor"
IMAGE_MODEL = "bytedance-seed/seedream-4.5"
MAX_STORY = 20000
MAX_NODES = 6
SCHEMA = """
CREATE TABLE IF NOT EXISTS creation_jobs (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, request_id TEXT NOT NULL,
    input_json TEXT NOT NULL, export_json TEXT, state TEXT NOT NULL,
    completed INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL DEFAULT 0,
    world_id TEXT, error TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL,
    UNIQUE(owner, request_id)
);
"""


class OpenRouterImages:
    def __init__(self, key: str, model: str = IMAGE_MODEL):
        self._key, self.model = key, model
        self.calls: list[dict] = []

    def generate(self, prompt: str, reference: str | None = None) -> str:
        body: dict = {"model": self.model, "prompt": prompt, "n": 1,
                      "resolution": "2K", "aspect_ratio": "16:9"}
        if reference:
            body["input_references"] = [{"type": "image_url", "image_url": {"url": reference}}]
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/images",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                     "X-Title": "SCAPE"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = json.load(response)
            image = raw["data"][0]
            source = f"data:{image.get('media_type', 'image/png')};base64,{image['b64_json']}"
            data = decode_data_url(source)
            if data is None or len(data) > MAX_IMAGE_BYTES:
                raise ValueError("image provider returned an oversized image")
            normalized = normalize_image(data)
            self.calls.append({"model": self.model, "cost": (raw.get("usage") or {}).get("cost")})
            self.calls = self.calls[-100:]
            return "data:image/png;base64," + base64.b64encode(normalized).decode()
        except Exception:
            # Do not forward provider bodies, URLs or credentials to users/logs.
            raise RuntimeError("Image generation failed. Try again shortly.") from None


def export_graph(graph, title: str, story: str) -> dict[str, Any]:
    if not 1 <= len(graph.nodes) <= MAX_NODES:
        raise ValueError("generated graph is outside the supported scene limit")
    scenes = {}
    for node in graph.nodes.values():
        prompt = " ".join(filter(None, [graph.background_prompt, node.prompt]))
        scenes[node.id] = {
            "summary": node.metadata.get("title") or node.metadata.get("title_ko") or node.id,
            "world_prompt": prompt,
            "expected_visuals": list(node.metadata.get("expected_visuals") or []),
            "important_objects": list(node.metadata.get("important_objects") or []),
            "transition_triggers": [
                {"id": edge.id, "next_scene_id": edge.target,
                 # The player-facing hint when the graph wrote one; the
                 # observation ids read as a list of words otherwise.
                 "condition": edge.hint or "; ".join(
                     value.replace("_", " ") for value in edge.required_observations) or
                 f"The route toward {graph.nodes[edge.target].metadata.get('title', edge.target)} is visible"}
                for edge in graph.edges.values() if edge.source == node.id
            ],
        }
    return {"graph": {"title": title, "active_scene_id": graph.initial_node_id, "scenes": scenes},
            "key_images": {}, "story": story}


class AuthoringService:
    """One active job per owner; checkpoint completed images and resume on retry.

    SQLite commits the finished job and its world in one transaction. HTTP
    retries reuse request_id. A restart exposes interrupted jobs as failed;
    explicit retry resumes from the last checkpoint instead of spending again
    on already saved graph/images. Provider calls in threads are not cancelled
    mid-request on shutdown; the checkpoint is written before the job stops.
    """
    def __init__(self, path: str, generator, images, *, lead_ins=None):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.execute("UPDATE creation_jobs SET state='failed', error=? WHERE state IN ('graph','images')",
                        ("Creation was interrupted. Retry to continue from saved progress.",))
        self.generator, self.images, self.lead_ins = generator, images, lead_ins
        self.tasks: dict[str, asyncio.Task] = {}
        self.closing = False

    def _row(self, owner: str, job_id: str):
        row = self.db.execute("SELECT * FROM creation_jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
        if row is None:
            raise AccountError("job_not_found", "Creation not found.", 404)
        return row

    @staticmethod
    def _public(row) -> dict:
        return {k: row[k] for k in ("id", "state", "completed", "total", "world_id", "error", "created_at", "updated_at")}

    def get(self, owner: str, job_id: str) -> dict:
        return self._public(self._row(owner, job_id))

    def list(self, owner: str) -> list[dict]:
        return [self._public(row) for row in self.db.execute(
            "SELECT * FROM creation_jobs WHERE owner=? ORDER BY created_at DESC LIMIT 20", (owner,))]

    def _capacity(self, owner: str):
        if self.closing or len(self.tasks) >= 2:
            raise AccountError("creation_busy", "All creation slots are in use. Try again shortly.", 429)
        if self.db.execute("SELECT 1 FROM creation_jobs WHERE owner=? AND state IN ('graph','images')", (owner,)).fetchone():
            raise AccountError("creation_active", "A world is already being created. Open its progress to continue.", 409)
        count = self.db.execute("SELECT COUNT(*) FROM worlds WHERE owner=?", (owner,)).fetchone()[0]
        if count >= MAX_WORLDS_PER_OWNER:
            raise AccountError("world_limit", "Your world library is full. Delete a world before creating another.", 409)

    def start(self, owner: str, body: dict) -> dict:
        title, story, request_id = (body.get(k) for k in ("title", "story", "request_id"))
        if (not isinstance(title, str) or not 1 <= len(title.strip()) <= 120
                or not isinstance(story, str) or not 1 <= len(story.strip()) <= MAX_STORY
                or not isinstance(request_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{16,80}", request_id)):
            raise AccountError("invalid_creation", "Add a title (up to 120 characters) and story (up to 20,000 characters).", 422)
        data = json.dumps({"title": title.strip(), "story": story.strip()}, sort_keys=True)
        existing = self.db.execute("SELECT * FROM creation_jobs WHERE owner=? AND request_id=?", (owner, request_id)).fetchone()
        if existing:
            if existing["input_json"] != data:
                raise AccountError("request_conflict", "This creation request was already used for a different story.", 409)
            return self._public(existing)
        self._capacity(owner)
        job_id, now = secrets.token_hex(12), time.time()
        self.db.execute("INSERT INTO creation_jobs (id,owner,request_id,input_json,state,created_at,updated_at) VALUES (?,?,?,?,'graph',?,?)",
                        (job_id, owner, request_id, data, now, now))
        self._launch(owner, job_id)
        return self.get(owner, job_id)

    def retry(self, owner: str, job_id: str) -> dict:
        row = self._row(owner, job_id)
        if row["state"] != "failed":
            return self._public(row)
        self._capacity(owner)
        self._update(job_id, state="images" if row["export_json"] else "graph", error=None)
        self._launch(owner, job_id)
        return self.get(owner, job_id)

    def _update(self, job_id: str, **fields):
        fields["updated_at"] = time.time()
        self.db.execute(f"UPDATE creation_jobs SET {','.join(k + '=?' for k in fields)} WHERE id=?",
                        (*fields.values(), job_id))

    def _launch(self, owner: str, job_id: str):
        task = asyncio.create_task(self._run(owner, job_id))
        self.tasks[job_id] = task
        def finished(done):
            if self.tasks.get(job_id) is done:
                self.tasks.pop(job_id, None)
        task.add_done_callback(finished)

    async def _run(self, owner: str, job_id: str):
        try:
            row = self._row(owner, job_id)
            data = json.loads(row["input_json"])
            if row["export_json"]:
                export = json.loads(row["export_json"])
            else:
                graph = await asyncio.to_thread(self.generator.generate, data["story"], story_id=f"world_{job_id}", title=data["title"])
                export = export_graph(graph, data["title"], data["story"])
                self._update(job_id, export_json=json.dumps(export), state="images", total=len(graph.nodes))
            # Entry image first; later scenes use it only as a visual-style reference.
            entry = export["graph"]["active_scene_id"]
            scenes = export["graph"]["scenes"]
            order = [entry, *(k for k in scenes if k != entry)]
            for scene_id in order:
                if self.closing:
                    raise RuntimeError("Creation was interrupted. Retry to continue from saved progress.")
                if scene_id in export["key_images"]:
                    continue
                prompt = ("Wide landscape establishing view, first-person eye-level camera, no visible player, "
                          "no captions or interface. " + scenes[scene_id]["world_prompt"])
                reference = export["key_images"].get(entry)
                if reference:
                    prompt += " Use the reference only for rendering style, palette and lighting. Depict the new scene described above."
                export["key_images"][scene_id] = await asyncio.to_thread(self.images.generate, prompt, reference)
                self._update(job_id, export_json=json.dumps(export), completed=len(export["key_images"]))
            convert_export(export)
            now, world_id = time.time(), secrets.token_hex(8)
            self.db.execute("BEGIN IMMEDIATE")
            try:
                if self.db.execute("SELECT COUNT(*) FROM worlds WHERE owner=?", (owner,)).fetchone()[0] >= MAX_WORLDS_PER_OWNER:
                    raise AccountError("world_limit", "World library is full.", 409)
                self.db.execute("INSERT INTO worlds (id,owner,title,scene_count,export_json,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
                                (world_id, owner, data["title"], len(scenes), json.dumps(export), now, now))
                self._update(job_id, state="done", world_id=world_id, export_json=None, error=None)
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            if self.lead_ins:
                await self.lead_ins.warm(export)
        except Exception as exc:
            log.warning("creation %s failed (%s)", job_id, type(exc).__name__)
            # A failed optional lead-in warm must not hide a successfully saved world.
            if self._row(owner, job_id)["state"] != "done":
                self._update(job_id, state="failed", error="Couldn't finish creating this world. Retry to continue from saved progress.")

    async def close(self):
        self.closing = True
        await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)
        self.db.close()
