import asyncio
import copy
import unittest

from scape_gateway.arrival import ArrivalGate
from scape_gateway.worlds import convert_export
from scape_story import DirectorContext, DirectorFrame, EventProposal, ProposalIntent
from scape_story.contracts import DirectorEdge
from scape_story.providers import DirectorCall

from test_gateway_worlds import product_export

HINTS = {"hall_to_left": {"hint": "Go through the red door on the left.", "landmark": "the red door", "kind": "reach"},
         "hall_to_right": {"hint": "Go through the iron gate on the right.", "landmark": "the iron gate", "kind": "reach"}}


def edge(edge_id, target, cues=("cue 1", "cue 2", "cue 3")):
    return DirectorEdge(id=edge_id, target_node_id=target, event_id=f"event_{target}",
                        required_observations=(f"{target}_close",), min_confidence=0.8, lead_in_prompts=cues)


def context(chunk=10, edges=None):
    edges = edges if edges is not None else (edge("hall_to_left", "left"), edge("hall_to_right", "right"))
    return DirectorContext(
        story_id="s", current_node_id="hall", chunk_id=chunk, allowed_edge_ids=tuple(e.id for e in edges),
        state={}, keyframes=(DirectorFrame(chunk - 2, b"start"), DirectorFrame(chunk, b"now")), allowed_edges=edges)


class Director:
    """Proposes one intent for one edge, as the VLM director would."""

    def __init__(self, intent, edge_id="hall_to_left"):
        self.intent, self.edge_id, self.last_call = intent, edge_id, None

    async def propose(self, ctx):
        decision = {ProposalIntent.STAGE: "stage_edge", ProposalIntent.COMMIT: "commit_edge"}[self.intent]
        self.last_call = DirectorCall("req", "m", ctx.chunk_id, 5, None, {}, decision, self.edge_id, 0.9, (), ("seen",))
        return EventProposal(request_id="req", current_node_id=ctx.current_node_id, edge_id=self.edge_id,
                             event_id="event_left", confidence=0.9, evidence=("seen",),
                             based_on_chunk=ctx.chunk_id, intent=self.intent)


def gate(positions, intent=ProposalIntent.STAGE, edge_id="hall_to_left"):
    asked, audit = [], []

    def checker(mark, start, latest):
        asked.append((mark["landmark"], start, latest))
        answer = positions[mark["landmark"]]
        if isinstance(answer, Exception):
            raise answer
        return {"position": answer, "arrived": answer in ("arrived", "passed")}
    made = ArrivalGate(Director(intent, edge_id), lambda **_: None, model_id="m", checker=checker,
                       audit_sink=audit.append)
    made.hints = HINTS
    return made, asked, audit


class ForkStagingTest(unittest.TestCase):
    def test_stages_the_edge_whose_landmark_is_nearest_not_the_one_the_director_named(self):
        made, asked, audit = gate({"the red door": "far", "the iron gate": "approaching"})
        proposal = asyncio.run(made.propose(context()))
        self.assertEqual(proposal.intent, ProposalIntent.STAGE)
        self.assertEqual((proposal.edge_id, proposal.event_id), ("hall_to_right", "event_right"))
        self.assertEqual((made.last_call.decision, made.last_call.edge_id), ("stage_edge", "hall_to_right"))
        self.assertEqual(sorted(asked), [("the iron gate", b"start", b"now"), ("the red door", b"start", b"now")])
        self.assertEqual(audit[-1]["fork_choice"]["director_edge"], "hall_to_left")
        self.assertEqual(audit[-1]["fork_choice"]["staged_edge"], "hall_to_right")

    def test_a_landmark_in_view_beats_one_out_of_view(self):
        made, _asked, _audit = gate({"the red door": "far", "the iron gate": "not_visible"})
        self.assertEqual(asyncio.run(made.propose(context())).edge_id, "hall_to_left")

    def test_waits_while_two_landmarks_are_equally_near(self):
        made, _asked, audit = gate({"the red door": "far", "the iron gate": "far"})
        self.assertIsNone(asyncio.run(made.propose(context())))
        self.assertEqual((made.last_call.decision, made.last_call.edge_id), ("no_event", None))
        self.assertIsNone(audit[-1]["fork_choice"]["staged_edge"])

    def test_waits_while_no_landmark_is_in_view_or_a_look_fails(self):
        made, _asked, _audit = gate({"the red door": "not_visible", "the iron gate": "not_visible"})
        self.assertIsNone(asyncio.run(made.propose(context())))
        made, _asked, _audit = gate({"the red door": RuntimeError("down"), "the iron gate": RuntimeError("down")})
        self.assertIsNone(asyncio.run(made.propose(context())))

    def test_a_scene_with_one_edge_is_staged_as_the_director_says(self):
        made, asked, _audit = gate({"the red door": "far"})
        proposal = asyncio.run(made.propose(context(edges=(edge("hall_to_left", "left"),))))
        self.assertEqual(proposal.edge_id, "hall_to_left")
        self.assertEqual(asked, [])

    def test_commit_at_a_fork_still_checks_only_the_committed_edge_twice(self):
        made, asked, _audit = gate({"the red door": "arrived", "the iron gate": "far"}, intent=ProposalIntent.COMMIT)
        first = asyncio.run(made.propose(context(chunk=10)))
        second = asyncio.run(made.propose(context(chunk=12)))
        self.assertIsNone(first)
        self.assertEqual(second.edge_id, "hall_to_left")
        self.assertEqual({landmark for landmark, _s, _l in asked}, {"the red door"})


class ForkHeadingTest(unittest.TestCase):
    """A checker that can answer "which exit is the player heading for" chooses the edge."""

    def gate(self, exit_index, scale=None):
        asked, audit = [], []

        def checker(mark, start, latest):
            asked.append(("scale", mark["landmark"]))
            return {"position": (scale or {})[mark["landmark"]], "arrived": True}

        def heading(landmarks, start, latest):
            asked.append(("heading", tuple(landmarks), start, latest))
            if isinstance(exit_index, Exception):
                raise exit_index
            return {"exit": exit_index, "choice": "unclear" if exit_index is None else f"exit_{exit_index + 1}", "p": 0.9}
        checker.heading = heading
        made = ArrivalGate(Director(ProposalIntent.STAGE), lambda **_: None, model_id="m", checker=checker,
                           audit_sink=audit.append)
        made.hints = HINTS
        return made, asked, audit

    def test_stages_the_exit_the_player_is_heading_for_with_one_question(self):
        made, asked, audit = self.gate(1)
        proposal = asyncio.run(made.propose(context()))
        self.assertEqual((proposal.edge_id, proposal.event_id), ("hall_to_right", "event_right"))
        self.assertEqual(asked, [("heading", ("the red door", "the iron gate"), b"start", b"now")])
        self.assertEqual(audit[-1]["fork_choice"]["rule"], "heading")
        self.assertEqual(audit[-1]["fork_choice"]["staged_edge"], "hall_to_right")

    def test_unclear_or_failed_heading_stages_nothing(self):
        for answer in (None, RuntimeError("down")):
            made, _asked, audit = self.gate(answer)
            self.assertIsNone(asyncio.run(made.propose(context())))
            self.assertEqual(made.last_call.decision, "no_event")
            self.assertIsNone(audit[-1]["fork_choice"]["staged_edge"])

    def test_decision_checker_offers_the_heading_question(self):
        from scape_gateway.arrival import decision_checker
        sent = []

        def post(body):
            sent.append(body)
            return {"answers": {"heading": {"choice": "exit_2", "probabilities": {"exit_2": 0.8, "unclear": 0.2}}}}
        check = decision_checker("key", "model", post=post)
        self.assertEqual(check.heading(["the red door", "the iron gate"], b"a", b"b"),
                         {"exit": 1, "choice": "exit_2", "p": 0.8})
        question = sent[0]["questions"]["heading"]
        self.assertEqual(sorted(question["criteria"]), ["exit_1", "exit_2", "unclear"])
        self.assertIn('exit_1 is "the red door"', question["instructions"])


class ChooseOnlyTest(unittest.TestCase):
    """check_commits=False: the fork choice stays, the director's commits pass through unchecked."""

    def test_commit_passes_without_a_check_and_fork_choice_still_applies(self):
        asked = []

        def checker(mark, start, latest):
            asked.append(("scale", mark["landmark"]))
            return {"position": "far", "arrived": False}

        def heading(landmarks, start, latest):
            asked.append(("heading", tuple(landmarks)))
            return {"exit": 1, "choice": "exit_2", "p": 0.9}
        checker.heading = heading
        made = ArrivalGate(Director(ProposalIntent.COMMIT), lambda **_: None, model_id="m", checker=checker,
                           check_commits=False)
        made.hints = HINTS
        proposal = asyncio.run(made.propose(context(chunk=10)))
        self.assertEqual((proposal.intent, proposal.edge_id), (ProposalIntent.COMMIT, "hall_to_left"))
        self.assertEqual(made.last_call.decision, "commit_edge")
        self.assertEqual(asked, [])
        made = ArrivalGate(Director(ProposalIntent.STAGE), lambda **_: None, model_id="m", checker=checker,
                           check_commits=False)
        made.hints = HINTS
        self.assertEqual(asyncio.run(made.propose(context())).edge_id, "hall_to_right")

    def test_choose_spec_builds_the_gate_without_commit_checks(self):
        from scape_gateway.qwen import director_factory
        factory = director_factory("choose:perplexity/pplx-decider-v1.1-27b", openrouter_key="k")
        gate = factory(lambda record: None)
        self.assertIs(type(gate), ArrivalGate)
        self.assertFalse(gate.check_commits)
        self.assertTrue(hasattr(gate.checker, "heading"))


class ForkTimerTest(unittest.TestCase):
    def test_walking_forward_stages_an_exit_only_where_there_is_one(self):
        export = product_export()
        graph, _images = convert_export(copy.deepcopy(export))
        node = next(n for n in graph["nodes"] if n["id"] == "a")
        self.assertEqual(node["metadata"]["forward_reveal_edge_id"], "e1")
        export["graph"]["scenes"]["c"] = {
            "id": "c", "summary": "A well", "world_prompt": "First person view. A well.",
            "expected_visuals": [], "important_objects": [], "transition_triggers": []}
        export["graph"]["scenes"]["a"]["transition_triggers"].append(
            {"id": "e2", "condition": "The player reaches the well.", "next_scene_id": "c"})
        graph, _images = convert_export(copy.deepcopy(export))
        node = next(n for n in graph["nodes"] if n["id"] == "a")
        self.assertNotIn("forward_reveal_edge_id", node["metadata"])
        self.assertEqual(len([e for e in graph["edges"] if e["source"] == "a"]), 2)


if __name__ == "__main__":
    unittest.main()
