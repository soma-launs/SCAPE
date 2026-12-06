"""ClockDirector: the study's scheduled comparator proposes from scene time only."""

import asyncio
import unittest

try:
    from scape_gateway.qwen import ClockDirector, QwenRelay, clock_director_factory, director_factory
    from scape_story import DirectorContext, DirectorEdge, ProposalIntent
except ModuleNotFoundError:  # the gateway environment (aiohttp) is not installed
    ClockDirector = None


def context(scene_seconds, *, staged=False, lead_in=True, edges=True):
    edge = DirectorEdge(
        id="room_to_hall", target_node_id="hall", event_id="open_door",
        required_observations=("door_open",), min_confidence=0.55,
        lead_in_prompts=("a cue", "a closer cue") if lead_in else ())
    return DirectorContext(
        story_id="story", current_node_id="room", chunk_id=7,
        allowed_edge_ids=("room_to_hall",) if edges else (), state={},
        scene_seconds=scene_seconds, allowed_edges=(edge,) if edges else (),
        active_lead_in_edge_id="room_to_hall" if staged else None)


@unittest.skipIf(ClockDirector is None, "gateway dependencies are not installed")
class ClockDirectorTest(unittest.TestCase):
    def propose(self, director, ctx):
        return asyncio.run(director.propose(ctx))

    def test_waits_then_stages_then_commits(self):
        director = ClockDirector(15, 30)
        self.assertIsNone(self.propose(director, context(14.9)))
        self.assertEqual(director.last_call.decision, "no_event")

        staged = self.propose(director, context(15.0))
        self.assertEqual(staged.intent, ProposalIntent.STAGE)
        self.assertEqual(staged.observations, ())  # a stage claims nothing
        self.assertTrue(staged.request_id.startswith("clock-"))

        # Already staged and before the commit time: nothing to do.
        self.assertIsNone(self.propose(director, context(20.0, staged=True)))

        commit = self.propose(director, context(30.0, staged=True))
        self.assertEqual(commit.intent, ProposalIntent.COMMIT)
        self.assertEqual(commit.observations, ("door_open",))
        self.assertEqual(commit.based_on_chunk, 7)
        self.assertIn("frames not inspected", commit.evidence[0])
        self.assertEqual(director.last_call.model_id, "clock:15:30")

    def test_commit_time_without_a_stage_stages_first(self):
        director = ClockDirector(15, 30)
        late = self.propose(director, context(40.0, staged=False))
        self.assertEqual(late.intent, ProposalIntent.STAGE)

    def test_edge_without_cues_commits_directly(self):
        director = ClockDirector(15, 30)
        self.assertIsNone(self.propose(director, context(20.0, lead_in=False)))
        commit = self.propose(director, context(30.0, lead_in=False))
        self.assertEqual(commit.intent, ProposalIntent.COMMIT)

    def test_terminal_scene_has_nothing_to_propose(self):
        director = ClockDirector(15, 30)
        self.assertIsNone(self.propose(director, context(99.0, edges=False)))

    def test_spec_parsing_and_relay_option(self):
        with self.assertRaises(ValueError):
            clock_director_factory("clock:30")
        with self.assertRaises(ValueError):
            clock_director_factory("clock:30:15")
        audits = []
        director = director_factory("clock:15:30")(audits.append)
        self.propose(director, context(16.0))
        self.assertEqual(audits[0]["parsed_response"]["decision"], "stage_edge")
        relay = QwenRelay(lambda sink: None, options={"clock:15:30": director_factory("clock:15:30")})
        self.assertTrue(relay.accepts("clock:15:30"))
        self.assertFalse(relay.accepts("clock:1:2"))


if __name__ == "__main__":
    unittest.main()
