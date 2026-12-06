"""Gateway: product world intake, pod bundle download, Qwen relay, persistence."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import tarfile
import tempfile
import unittest
from types import SimpleNamespace

try:
    import aiohttp
    from aiohttp.test_utils import TestClient, TestServer
    from PIL import Image
except ImportError:  # pragma: no cover
    aiohttp = None

if aiohttp is not None:
    from scape_gateway.app import GatewayConfig, create_app, parse_tokens
    from scape_gateway.bundles import LocalBundleStore
    from scape_gateway.lead_ins import EdgeCue, LeadInService
    from scape_gateway.pods import PodHandle
    from scape_gateway.qwen import QWEN_MODEL_ID, QwenRelay
    from scape_gateway.sessions import SessionLimits, SessionManager, SessionState
    from scape_gateway.store import SessionStore
    from scape_gateway.worlds import (
        CANONICAL_SIZE,
        WorldError,
        convert_export,
        normalize_image,
    )

TOKEN = "t" * 32
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def image_data_url(width: int, height: int, color=(40, 90, 160)) -> str:
    out = io.BytesIO()
    Image.new("RGB", (width, height), color).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def product_export(**overrides) -> dict:
    """Minimal export in scape-product's build_story_export shape."""

    export = {
        "graph": {
            "title": "Tiny World",
            "active_scene_id": "a",
            "scenes": {
                "a": {
                    "id": "a", "summary": "A forest path",
                    "world_prompt": "First person view. A forest path.",
                    "expected_visuals": ["trees"], "important_objects": ["@lamp (lamp)"],
                    "transition_triggers": [{
                        "id": "e1", "condition": "The player reaches the old gate!",
                        "next_scene_id": "b", "required_consecutive_observations": 2,
                    }],
                    "min_seconds_before_update": 3.0,
                },
                "b": {
                    "id": "b", "summary": "An old gate", "world_prompt": "First person view. A gate.",
                    "expected_visuals": [], "important_objects": [], "transition_triggers": [],
                },
            },
        },
        "key_images": {"a": image_data_url(1600, 900), "b": image_data_url(600, 900)},
        "story": "tiny",
    }
    export.update(overrides)
    return export


@unittest.skipIf(aiohttp is None, "aiohttp/Pillow not installed")
class ConversionTests(unittest.TestCase):
    def test_maps_scenes_triggers_and_fallback(self):
        graph, images = convert_export(product_export(), navigation_fallback_chunks=12)
        self.assertEqual(graph["initial_node_id"], "a")
        self.assertEqual(set(images), {"a", "b"})
        edge = graph["edges"][0]
        # Without an authored cue the template names the target landmark.
        self.assertEqual(edge["required_observations"], ["an_old_gate_clearly_visible_ahead"])
        # The target has a key image, so its scene starts from it.
        self.assertEqual(edge["transition_mode"], "anchor_reset_kv")
        self.assertEqual(edge["min_confidence"], 0.82)
        self.assertEqual(len(edge["lead_in"]["prompts"]), 3)
        self.assertEqual(edge["lead_in"]["stage_after_seconds"], [0, 4, 8])
        self.assertEqual(edge["lead_in"]["min_confidence"], 0.55)
        node_a = next(n for n in graph["nodes"] if n["id"] == "a")
        self.assertEqual(node_a["anchor_path"], "anchors/a.png")
        self.assertEqual(node_a["metadata"]["forward_reveal_edge_id"], "e1")
        self.assertEqual(node_a["metadata"]["forward_reveal_chunks"], 12)
        self.assertEqual(node_a["metadata"]["forward_reveal_observation"],
                         edge["required_observations"][0])

    def test_target_without_key_image_keeps_recent_memory(self):
        export = product_export()
        del export["key_images"]["b"]
        graph, _ = convert_export(export)
        self.assertEqual(graph["edges"][0]["transition_mode"], "prompt_keep_recent")

    def test_authored_cue_replaces_the_template(self):
        cue = EdgeCue(observation="rusted_gate_fills_view",
                      prompts=("A gate far ahead.", "The same gate nearer.", "The same gate fills the view."),
                      source="qwen")
        graph, _ = convert_export(product_export(), cues={"e1": cue})
        edge = graph["edges"][0]
        self.assertEqual(edge["required_observations"], ["rusted_gate_fills_view"])
        self.assertEqual(edge["lead_in"]["prompts"], list(cue.prompts))

    def test_movement_can_only_stage_the_cue_never_commit(self):
        from scape_story.contracts import ProposalIntent, StoryGraph
        from scape_story.navigation import build_forward_reveal_proposal

        graph, _ = convert_export(product_export(), navigation_fallback_chunks=4)
        proposal = build_forward_reveal_proposal(
            StoryGraph.from_dict(graph), current_node_id="a",
            consecutive_forward_chunks=4, based_on_chunk=9)
        self.assertEqual(proposal.intent, ProposalIntent.STAGE)
        self.assertEqual(proposal.observations, ())

    def test_fallback_can_be_disabled(self):
        graph, _ = convert_export(product_export(), navigation_fallback_chunks=0)
        node_a = next(n for n in graph["nodes"] if n["id"] == "a")
        self.assertNotIn("forward_reveal_edge_id", node_a["metadata"])

    def test_rejects_unplayable_exports(self):
        export = product_export()
        del export["key_images"]["a"]
        with self.assertRaisesRegex(WorldError, "entry scene needs a key image"):
            convert_export(export)
        export = product_export()
        export["graph"]["scenes"]["a"]["transition_triggers"][0]["next_scene_id"] = "zzz"
        with self.assertRaisesRegex(WorldError, "unknown scene"):
            convert_export(export)
        with self.assertRaises(WorldError):
            convert_export({"graph": {"scenes": {}}})

    def test_images_become_canonical_832x480(self):
        for size in ((1600, 900), (600, 900), (832, 480)):
            data = normalize_image(base64.b64decode(image_data_url(*size).split(",", 1)[1]))
            self.assertEqual(Image.open(io.BytesIO(data)).size, CANONICAL_SIZE)


class FakeRunPod:
    def __init__(self):
        self.envs = []
        self.released = []

    async def acquire(self, session_id, progress, env=None):
        self.envs.append(dict(env or {}))
        return PodHandle("pod-1", "http://127.0.0.1:1")  # never ready; tests don't need it

    async def release(self, handle):
        self.released.append(handle.pod_id)

    async def sweep_orphans(self, active):
        return []


class FakeDirector:
    def __init__(self, audit_sink):
        self.audit_sink = audit_sink
        self.last_call = None

    async def propose(self, context):
        self.audit_sink({"prompt": "p", "chunk": context.chunk_id})
        self.last_call = SimpleNamespace(
            request_id="r1", model_id=QWEN_MODEL_ID, based_on_chunk=context.chunk_id,
            latency_ms=1234, bedrock_request_id="b1", usage={"inputTokens": 10},
            decision="no_event", edge_id=None, confidence=0.1, observations=(), evidence=(),
        )
        return None


class OtherFakeDirector(FakeDirector):
    async def propose(self, context):
        await super().propose(context)
        self.last_call.model_id = "test/kimi"
        return None


class FakeLeadInAuthor:
    def __init__(self):
        self.calls = 0

    def author(self, items):
        self.calls += 1
        return {item.edge_id: EdgeCue(
            observation="stone_gate_fills_view",
            prompts=("A stone gate far ahead.", "The same stone gate nearer.",
                     "The same stone gate fills the view."),
            source="qwen") for item in items}


def wire_context(chunk_id: int = 5) -> dict:
    from scape_story import DirectorContext, DirectorFrame
    from scape_story.providers import director_context_to_wire

    return director_context_to_wire(DirectorContext(
        story_id="s", current_node_id="a", chunk_id=chunk_id, allowed_edge_ids=("e1",),
        state={}, keyframes=(DirectorFrame(chunk_id, b"jpeg"),),
    ))


@unittest.skipIf(aiohttp is None, "aiohttp/Pillow not installed")
class WorldSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.backend = FakeRunPod()
        self.store = SessionStore(":memory:")
        self.manager = SessionManager(
            self.backend,
            limits=SessionLimits(max_active_sessions=2, ready_timeout=3600),
            ready_poll_interval=3600,
            store=self.store,
            bundles=LocalBundleStore(self.tmp.name),
            pod_env=lambda s: {"LINGBOT_BUNDLE_URL": "https://gw.test/internal/pods/bundle",
                               "LINGBOT_POD_TOKEN": s.pod_token},
        )
        self.relay = QwenRelay(FakeDirector, max_calls_per_session=2,
                               options={"openrouter:test/kimi": OtherFakeDirector})
        self.author = FakeLeadInAuthor()
        app = create_app(self.manager, parse_tokens(f"alice:{TOKEN}"), reap_interval=3600,
                         config=GatewayConfig(), qwen=self.relay,
                         lead_ins=LeadInService(self.author, self.store))
        self.client = TestClient(TestServer(app))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        self.tmp.cleanup()

    async def start_world(self) -> dict:
        resp = await self.client.post("/api/sessions", headers=AUTH, json={"world": product_export()})
        self.assertEqual(resp.status, 201, await resp.text())
        body = await resp.json()
        for _ in range(100):
            if self.backend.envs:
                break
            await asyncio.sleep(0.01)
        return body

    async def test_world_is_bundled_and_handed_to_the_pod(self):
        body = await self.start_world()
        self.assertEqual(body["world"], {"title": "Tiny World", "story_id": "tiny-world", "scene_count": 2})
        env = self.backend.envs[0]
        session = self.manager.get(body["session_id"])
        self.assertEqual(env["LINGBOT_POD_TOKEN"], session.pod_token)
        self.assertNotIn(session.pod_token, json.dumps(body))  # never shown to the app

        resp = await self.client.get("/internal/pods/bundle",
                                     headers={"Authorization": f"Bearer {session.pod_token}"})
        self.assertEqual(resp.status, 200)
        with tarfile.open(fileobj=io.BytesIO(await resp.read())) as tar:
            names = set(tar.getnames())
            graph = json.load(tar.extractfile("graph.json"))
        self.assertTrue({"graph.json", "entry.png", "anchors/a.png", "anchors/b.png"} <= names)
        self.assertEqual(graph["initial_node_id"], "a")
        # The pod's graph carries the authored cue, not the template.
        self.assertEqual(graph["edges"][0]["required_observations"], ["stone_gate_fills_view"])
        self.assertEqual(graph["edges"][0]["lead_in"]["prompts"][2], "The same stone gate fills the view.")

    async def test_a_world_is_authored_once(self):
        await self.start_world()
        resp = await self.client.delete(f"/api/sessions/{self.manager.active()[0].id}", headers=AUTH)
        self.assertIn(resp.status, (200, 204))
        await self.start_world()
        self.assertEqual(self.author.calls, 1)

    async def test_bundle_requires_the_session_pod_token(self):
        await self.start_world()
        for headers in ({}, {"Authorization": "Bearer nope"}, AUTH):
            resp = await self.client.get("/internal/pods/bundle", headers=headers)
            self.assertEqual(resp.status, 401)

    async def test_ended_session_token_stops_working(self):
        body = await self.start_world()
        session = self.manager.get(body["session_id"])
        await self.client.delete(f"/api/sessions/{body['session_id']}", headers=AUTH)
        resp = await self.client.get("/internal/pods/bundle",
                                     headers={"Authorization": f"Bearer {session.pod_token}"})
        self.assertEqual(resp.status, 401)

    async def test_invalid_world_is_rejected_before_any_pod(self):
        export = product_export()
        del export["key_images"]["a"]
        resp = await self.client.post("/api/sessions", headers=AUTH, json={"world": export})
        self.assertEqual(resp.status, 422)
        self.assertEqual((await resp.json())["error"]["code"], "invalid_world")
        self.assertEqual(self.backend.envs, [])

    async def test_non_https_image_urls_are_refused(self):
        export = product_export()
        export["key_images"]["a"] = "http://169.254.169.254/latest/meta-data"
        resp = await self.client.post("/api/sessions", headers=AUTH, json={"world": export})
        self.assertEqual(resp.status, 422)

    async def test_qwen_relay_answers_records_and_enforces_budget(self):
        body = await self.start_world()
        token = self.manager.get(body["session_id"]).pod_token
        pod = {"Authorization": f"Bearer {token}"}
        payload = {"model_id": QWEN_MODEL_ID, "context": wire_context(5)}
        for _ in range(2):
            resp = await self.client.post("/internal/qwen/propose", headers=pod, json=payload)
            self.assertEqual(resp.status, 200)
            result = await resp.json()
            self.assertIsNone(result["proposal"])
            self.assertEqual(result["call"]["latency_ms"], 1234)
            self.assertEqual(result["audit"]["chunk"], 5)
        resp = await self.client.post("/internal/qwen/propose", headers=pod, json=payload)
        self.assertEqual(resp.status, 429)
        self.assertEqual(self.store.qwen_call_count(body["session_id"]), 2)

        resp = await self.client.post("/internal/qwen/propose", headers=pod,
                                      json={"model_id": "other", "context": wire_context()})
        self.assertIn(resp.status, (400, 429))
        resp = await self.client.post("/internal/qwen/propose", headers=AUTH, json=payload)
        self.assertEqual(resp.status, 401)

    async def test_a_session_can_pick_another_director(self):
        resp = await self.client.post("/api/sessions", headers=AUTH,
                                      json={"world": product_export(), "director": "openrouter:test/kimi"})
        self.assertEqual(resp.status, 201, await resp.text())
        body = await resp.json()
        self.assertEqual(body["director"], "openrouter:test/kimi")
        token = self.manager.get(body["session_id"]).pod_token
        # The pod still sends the default model id; the gateway routes the call.
        resp = await self.client.post("/internal/qwen/propose",
                                      headers={"Authorization": f"Bearer {token}"},
                                      json={"model_id": QWEN_MODEL_ID, "context": wire_context(5)})
        self.assertEqual(resp.status, 200)
        self.assertEqual((await resp.json())["call"]["model_id"], "test/kimi")

    async def test_unknown_director_is_refused_before_any_pod(self):
        resp = await self.client.post("/api/sessions", headers=AUTH,
                                      json={"world": product_export(), "director": "openrouter:nope"})
        self.assertEqual(resp.status, 400)
        self.assertEqual(self.backend.envs, [])

    async def test_sessions_persist_and_list(self):
        body = await self.start_world()
        row = self.store.get(body["session_id"])
        self.assertEqual(row["story_id"], "tiny-world")
        self.assertTrue(row["bundle_key"].endswith("bundle.tar.gz"))
        resp = await self.client.get("/api/sessions", headers=AUTH)
        listed = (await resp.json())["sessions"]
        self.assertEqual(listed[0]["session_id"], body["session_id"])
        self.assertNotIn("pod_id", listed[0])


@unittest.skipIf(aiohttp is None, "aiohttp/Pillow not installed")
class StoreTests(unittest.TestCase):
    def test_restart_marks_open_sessions_failed(self):
        store = SessionStore(":memory:")
        base = {"owner": "o", "created_at": 1.0, "updated_at": 1.0, "events_json": "[]"}
        store.save({**base, "id": "open", "state": "playing"})
        store.save({**base, "id": "done", "state": "ended"})
        interrupted = store.interrupt_unfinished()
        self.assertEqual([r["id"] for r in interrupted], ["open"])
        self.assertEqual(store.get("open")["state"], "failed")
        self.assertEqual(store.get("open")["error_code"], "gateway_restarted")
        self.assertEqual(store.get("done")["state"], "ended")


if __name__ == "__main__":
    unittest.main()
