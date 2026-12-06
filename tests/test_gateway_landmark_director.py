"""Keep the information-matched comparator a single model decision."""

import asyncio
import dataclasses
import json
import unittest
from unittest.mock import patch

from scape_gateway.landmark_director import LandmarkDirector
from scape_gateway.qwen import QWEN_MODEL_ID, QwenRelay, director_factory
from scape_story import DirectorContext, DirectorEdge, DirectorFrame, ProposalIntent
from scape_story.providers import director_context_to_wire


def context(chunk=10, node="hall", staged=None):
    edges = tuple(DirectorEdge(
        id=f"hall_to_{side}", target_node_id=side, event_id=f"event_{side}",
        required_observations=(f"{side}_close",), min_confidence=0.8,
        lead_in_prompts=("cue1", "cue2", "cue3")) for side in ("left", "right"))
    return DirectorContext(
        story_id="s", current_node_id=node, chunk_id=chunk, state={},
        allowed_edge_ids=tuple(e.id for e in edges), allowed_edges=edges,
        keyframes=(DirectorFrame(chunk-2, f"frame{chunk-2}".encode()),
                   DirectorFrame(chunk, f"frame{chunk}".encode())),
        active_lead_in_edge_id=staged)


class Client:
    def __init__(self, decision="no_event"):
        self.calls = []
        self.decision = decision

    def converse(self, **request):
        self.calls.append(request)
        edge = None if self.decision == "no_event" else "hall_to_right"
        answer = {"decision": self.decision, "edge_id": edge, "confidence": 0.9,
                  "observations": ["right_close"] if self.decision == "commit_edge" else [],
                  "evidence": ["The iron gate is ahead."]}
        return {"output": {"message": {"content": [{"text": json.dumps(answer)}]}}}


def make(decision="no_event"):
    client = Client(decision)
    director = LandmarkDirector(client, max_image_edge=None)
    director.hints = {
        "hall_to_left": {"landmark": "the red door", "kind": "reach"},
        "hall_to_right": {"landmark": "the iron gate", "kind": "reach"}}
    return client, director


def images(request):
    return [part["image"]["source"]["bytes"]
            for part in request["messages"][0]["content"] if "image" in part]


class LandmarkDirectorTest(unittest.TestCase):
    def test_scene_start_is_retained_and_resets_with_scene(self):
        client, director = make()
        for ctx in (context(), context(chunk=20), context(chunk=30, node="next")):
            asyncio.run(director.propose(ctx))
        self.assertEqual(images(client.calls[1]), [b"frame8", b"frame20"])
        self.assertEqual(images(client.calls[2]), [b"frame28", b"frame30"])
        self.assertEqual(len(client.calls), 3)

    def test_one_model_commit_is_returned_without_a_second_check(self):
        client, director = make("commit_edge")
        proposal = asyncio.run(director.propose(context(staged="hall_to_right")))
        self.assertEqual(proposal.intent, ProposalIntent.COMMIT)
        self.assertEqual(proposal.edge_id, "hall_to_right")
        self.assertEqual(proposal.observations, ("right_close",))
        self.assertEqual(len(client.calls), 1)

    def test_fork_question_and_edge_mapping_follow_reordered_edges(self):
        client, director = make("stage_edge")
        ctx = context()
        ctx = dataclasses.replace(ctx, allowed_edge_ids=tuple(reversed(ctx.allowed_edge_ids)),
                                  allowed_edges=tuple(reversed(ctx.allowed_edges)))
        proposal = asyncio.run(director.propose(ctx))
        text = client.calls[0]["messages"][0]["content"][0]["text"]
        extra = json.loads(text.split("Landmark decision criteria:\n")[1])
        self.assertEqual(extra["heading_edges"]["exit_1"], "hall_to_right")
        self.assertIn("iron gate", extra["heading_question"]["criteria"]["exit_1"])
        self.assertEqual(proposal.edge_id, "hall_to_right")
        self.assertEqual(len(client.calls), 1)

    def test_missing_landmark_fails_before_any_paid_call(self):
        client, director = make()
        director.hints = {}
        with self.assertRaisesRegex(ValueError, "prepared landmark"):
            asyncio.run(director.propose(context()))
        self.assertEqual(client.calls, [])

    def test_factory_routes_only_explicit_option(self):
        with patch.object(LandmarkDirector, "from_boto3", return_value="new director") as factory:
            self.assertEqual(director_factory("landmark-director")(lambda row: None), "new director")
        self.assertEqual(factory.call_args.kwargs["model_id"], "qwen.qwen3-vl-235b-a22b")

    def test_gateway_relay_injects_landmarks_and_keeps_sessions_separate(self):
        clients = []

        def factory(audit_sink):
            client = Client("commit_edge")
            clients.append(client)
            return LandmarkDirector(client, max_image_edge=None, audit_sink=audit_sink)

        relay = QwenRelay(lambda sink: self.fail("default director selected"),
                          options={"landmark-director": factory})
        hints = make()[1].hints
        for session, chunk in (("a", 10), ("a", 20), ("b", 30)):
            result = asyncio.run(relay.propose(
                session, {"model_id": QWEN_MODEL_ID, "context": director_context_to_wire(
                    context(chunk=chunk, staged="hall_to_right"))},
                "landmark-director", hints))
            self.assertEqual(result["proposal"]["edge_id"], "hall_to_right")
            self.assertEqual(result["call"]["decision"], "commit_edge")
            self.assertIn("iron gate", result["audit"]["user_prompt"])
        self.assertEqual([len(client.calls) for client in clients], [2, 1])
        self.assertEqual(images(clients[0].calls[-1]), [b"frame8", b"frame20"])
        self.assertEqual(images(clients[1].calls[-1]), [b"frame28", b"frame30"])


if __name__ == "__main__":
    unittest.main()
