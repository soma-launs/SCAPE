import asyncio
import json
import unittest

from scape_gateway.arrival import ArrivalGate, arrival_request
from scape_gateway.landmarks import (author_landmarks, landmarks_of, parse_landmark, parse_position,
                                     scale_question)
from scape_gateway.qwen import ARRIVAL_SPEC, director_factory
from scape_story import DirectorContext, DirectorFrame, EventProposal, ProposalIntent
from scape_story.providers import DirectorCall

HINTS = {"hall_to_room": {"hint": "Go through the door.", "landmark": "the oak door", "kind": "reach"}}


def context(node="hall", chunk=10, frames=((8, b"old"), (10, b"new"))):
    return DirectorContext(
        story_id="s", current_node_id=node, chunk_id=chunk, allowed_edge_ids=("hall_to_room",),
        state={}, keyframes=tuple(DirectorFrame(c, data) for c, data in frames))


class FakeDirector:
    def __init__(self, intent):
        self.intent, self.last_call, self.asked = intent, None, []

    async def propose(self, ctx):
        self.asked.append(ctx.chunk_id)
        decision = {None: "no_event", ProposalIntent.STAGE: "stage_edge",
                    ProposalIntent.COMMIT: "commit_edge"}[self.intent]
        self.last_call = DirectorCall("req", "m", ctx.chunk_id, 5, None, {}, decision,
                                      "hall_to_room" if self.intent else None, 0.9, ("door_close",), ("seen",))
        if self.intent is None:
            return None
        return EventProposal(request_id="req", current_node_id=ctx.current_node_id, edge_id="hall_to_room",
                             event_id=None, confidence=0.9, observations=("door_close",),
                             evidence=("seen",), based_on_chunk=ctx.chunk_id, intent=self.intent)


def gate(intent, positions, calls, hints=HINTS, **options):
    answers = iter(positions)

    def converse(**request):
        calls.append(request)
        return {"output": {"message": {"content": [{"text": json.dumps({"position": next(answers)})}]}}}
    made = ArrivalGate(FakeDirector(intent), converse, model_id="m", **options)
    made.hints = hints
    return made


def run(made, *chunks, node="hall"):
    return [asyncio.run(made.propose(context(node=node, chunk=c, frames=((c, b"f%d" % c),)))) for c in chunks]


class ArrivalGateTest(unittest.TestCase):
    def test_commit_needs_two_looks_in_a_row(self):
        calls = []
        made = gate(ProposalIntent.COMMIT, ["arrived", "approaching", "arrived", "passed"], calls)
        first, second, third, fourth = run(made, 10, 14, 18, 22)
        self.assertEqual([first, second, third], [None, None, None])
        self.assertEqual(fourth.based_on_chunk, 22)
        self.assertTrue(fourth.request_id.startswith("qwen-"))
        self.assertEqual(fourth.observations, ("door_close",))
        self.assertEqual(made.last_call.decision, "commit_edge")
        self.assertEqual(made.base.asked, [10])  # the director spoke once; later calls only look
        self.assertEqual(len(calls), 4)

    def test_one_look_is_enough_when_configured(self):
        calls = []
        made = gate(ProposalIntent.COMMIT, ["arrived"], calls, required_looks=1)
        self.assertIsNotNone(run(made, 10)[0])

    def test_far_answers_never_commit(self):
        for position in ("approaching", "far", "not_visible", "nonsense"):
            calls = []
            made = gate(ProposalIntent.COMMIT, [position] * 3, calls)
            self.assertEqual(run(made, 10, 14, 18), [None, None, None])
            self.assertEqual(made.last_call.decision, "no_event")

    def test_check_sees_scene_start_newest_frame_and_only_the_landmark(self):
        calls = []
        made = gate(ProposalIntent.COMMIT, ["arrived", "arrived"], calls)
        asyncio.run(made.propose(context(chunk=10, frames=((8, b"first"), (10, b"second")))))
        asyncio.run(made.propose(context(chunk=20, frames=((18, b"third"), (20, b"fourth")))))
        content = calls[-1]["messages"][0]["content"]
        images = [part["image"]["source"]["bytes"] for part in content if "image" in part]
        self.assertEqual(images, [b"first", b"fourth"])
        self.assertIn("the oak door", content[0]["text"])
        self.assertNotIn("door_close", json.dumps([part.get("text") for part in content]))

    def test_new_scene_starts_over(self):
        calls = []
        made = gate(ProposalIntent.COMMIT, ["arrived", "arrived", "arrived"], calls)
        run(made, 10)
        self.assertEqual(run(made, 30, node="room"), [None])  # one look in the new scene
        images = [part["image"]["source"]["bytes"] for part in calls[-1]["messages"][0]["content"] if "image" in part]
        self.assertEqual(images, [b"f30", b"f30"])
        self.assertEqual(made.base.asked, [10, 30])

    def test_stage_and_no_event_are_not_checked(self):
        for intent in (None, ProposalIntent.STAGE):
            calls = []
            made = gate(intent, ["far"], calls)
            proposal = run(made, 10)[0]
            self.assertEqual(proposal is None, intent is None)
            self.assertEqual(calls, [])

    def test_landmark_is_named_from_the_hint_once_when_missing(self):
        calls = []

        def converse(**request):
            calls.append(request)
            text = request["messages"][0]["content"][0]["text"]
            reply = {"landmark": "the oak door", "kind": "reach"} if "Name the exit landmark" in text \
                else {"position": "arrived"}
            return {"output": {"message": {"content": [{"text": json.dumps(reply)}]}}}
        made = ArrivalGate(FakeDirector(ProposalIntent.COMMIT), converse, model_id="m")
        made.hints = {"hall_to_room": {"hint": "Go through the door."}}
        self.assertIsNotNone(run(made, 10, 14)[1])
        self.assertEqual(sum("Name the exit landmark" in c["messages"][0]["content"][0]["text"] for c in calls), 1)

    def test_commit_without_a_landmark_or_with_a_failed_check_is_held(self):
        calls = []
        made = gate(ProposalIntent.COMMIT, ["arrived"] * 2, calls, hints={})
        self.assertEqual(run(made, 10, 14), [None, None])

        def broken(**request):
            raise TimeoutError("slow")
        made = ArrivalGate(FakeDirector(ProposalIntent.COMMIT), broken, model_id="m")
        made.hints = HINTS
        self.assertEqual(run(made, 10, 14), [None, None])


class DecisionCheckerTest(unittest.TestCase):
    def reply(self, choice, **probabilities):
        return {"model": "decider", "answers": {"position": {"type": "choice", "choice": choice,
                                                              "probabilities": probabilities}}}

    def test_gate_uses_the_checker_and_keeps_the_two_look_rule(self):
        from scape_gateway.arrival import decision_checker

        sent = []
        replies = iter([self.reply("arrived", arrived=0.8, approaching=0.2),
                        self.reply("passed", passed=0.6, arrived=0.3, approaching=0.1)])

        def post(body):
            sent.append(body)
            return next(replies)
        made = ArrivalGate(FakeDirector(ProposalIntent.COMMIT), None, model_id="m",
                           checker=decision_checker("key", "x/decider", post=post))
        made.hints = HINTS
        first, second = run(made, 10, 14)
        self.assertIsNone(first)
        self.assertIsNotNone(second)
        self.assertEqual(sent[0]["model"], "x/decider")
        self.assertIn("the oak door", sent[0]["questions"]["position"]["instructions"])
        self.assertEqual(sorted(sent[0]["questions"]["position"]["criteria"]),
                         ["approaching", "arrived", "far", "not_visible", "passed"])
        self.assertEqual(sum(part["type"] == "image_url" for part in sent[0]["state"]), 2)

    def test_parse_decision(self):
        from scape_gateway.landmarks import parse_decision

        verdict = parse_decision(self.reply("arrived", arrived=0.55, passed=0.2, approaching=0.25))
        self.assertTrue(verdict["arrived"])
        self.assertEqual(verdict["p_arrived"], 0.75)
        self.assertFalse(parse_decision(self.reply("approaching", approaching=0.9, arrived=0.1))["arrived"])
        self.assertFalse(parse_decision({"answers": {}})["arrived"])

    def test_threshold_replaces_the_top_choice(self):
        from scape_gateway.arrival import decision_checker

        reply = self.reply("approaching", approaching=0.6, arrived=0.3, passed=0.1)
        plain = decision_checker("key", "x/decider", post=lambda body: reply)
        lowered = decision_checker("key", "x/decider", threshold=0.35, post=lambda body: reply)
        mark = {"landmark": "the oak door", "kind": "reach"}
        self.assertFalse(plain(mark, b"a", b"b")["arrived"])
        self.assertTrue(lowered(mark, b"a", b"b")["arrived"])
        self.assertTrue(callable(director_factory("arrival:x/decider@0.35", openrouter_key="k")))
        with self.assertRaises(ValueError):
            director_factory("arrival:x/decider@1.5", openrouter_key="k")

    def test_generative_checker(self):
        from scape_gateway.arrival import llm_checker

        sent = []

        def post(body):
            sent.append(body)
            return {"model": "g/flash", "choices": [{"message": {"content": '{"position": "arrived", "reason": "x"}'}}]}
        check = llm_checker("key", "g/flash", post=post)
        verdict = check({"landmark": "the oak door", "kind": "reach"}, b"a", b"b")
        self.assertTrue(verdict["arrived"])
        self.assertEqual(sent[0]["model"], "g/flash")
        parts = sent[0]["messages"][1]["content"]
        self.assertIn("the oak door", parts[0]["text"])
        self.assertEqual(sum(part["type"] == "image_url" for part in parts), 2)
        self.assertTrue(callable(director_factory("arrival:llm:g/flash", openrouter_key="k")))

    def test_spec_needs_a_key(self):
        with self.assertRaises(ValueError):
            director_factory("arrival:x/decider")
        self.assertTrue(callable(director_factory("arrival:x/decider", openrouter_key="k")))


class LandmarkTest(unittest.TestCase):
    def test_parsing(self):
        self.assertTrue(parse_position('{"position": "Passed", "reason": "x"}')["arrived"])
        self.assertFalse(parse_position('{"position": "approaching"}')["arrived"])
        self.assertFalse(parse_position("not json")["arrived"])
        self.assertEqual(parse_landmark('{"landmark": "the red door", "kind": "reach"}'),
                         {"landmark": "the red door", "kind": "reach"})
        self.assertIsNone(parse_landmark('{"landmark": "", "kind": "reach"}'))
        self.assertIn("the red door", scale_question("the red door"))
        self.assertIn("appears", scale_question("a portal", "appear"))
        self.assertEqual(arrival_request("m", "q", b"a", b"b")["inferenceConfig"]["temperature"], 0.0)
        self.assertTrue(callable(director_factory(ARRIVAL_SPEC)))

    def test_authoring_fills_only_missing_landmarks(self):
        export = {"graph": {"scenes": {
            "hall": {"summary": "Hall", "world_prompt": "A hall.", "transition_triggers": [
                {"id": "a", "next_scene_id": "room", "condition": "Go through the oak door."},
                {"id": "b", "next_scene_id": "room", "condition": "Climb the stairs.", "landmark": "the stairs"}]},
            "room": {"summary": "Room", "transition_triggers": []}}}}
        asked = []

        def converse(**request):
            asked.append(request)
            return {"output": {"message": {"content": [{"text": '{"landmark": "the oak door", "kind": "reach"}'}]}}}
        self.assertEqual(author_landmarks(export, converse, "m"), 1)
        self.assertEqual(len(asked), 1)
        self.assertEqual(landmarks_of(export), {"a": {"landmark": "the oak door", "kind": "reach"},
                                                "b": {"landmark": "the stairs", "kind": "reach"}})


if __name__ == "__main__":
    unittest.main()
