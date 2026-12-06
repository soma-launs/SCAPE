import asyncio
import unittest

from scape_story import (
    DirectorContext,
    DirectorEdge,
    EventProposal,
    ProposalIntent,
    ReplayDirector,
    StoryController,
    StoryGraph,
    resolve_live_director_decision,
)


def context(*, edges=1, lead_in=False, active_edge_id=None,
            trigger_type="automatic", observations=()):
    allowed = tuple(
        DirectorEdge(
            id=f"edge-{index}",
            target_node_id=f"scene-{index + 1}",
            event_id=f"event-{index}",
            required_observations=(
                (f"visible-{index}",) if lead_in else observations
            ),
            min_confidence=0.95,
            trigger_type=trigger_type,
            lead_in_prompts=(
                ("A faint red doorway appears.", "The red doorway fills the view.")
                if lead_in else ()
            ),
            lead_in_min_confidence=(0.55 if lead_in else None),
        )
        for index in range(edges)
    )
    return DirectorContext(
        story_id="long-story",
        current_node_id="scene-0",
        chunk_id=7,
        allowed_edge_ids=tuple(edge.id for edge in allowed),
        allowed_edges=allowed,
        state={},
        active_lead_in_edge_id=active_edge_id,
        lead_in_stage=(0 if active_edge_id is not None else None),
        lead_in_started_chunk=(5 if active_edge_id is not None else None),
    )


class LiveDirectorDecisionTest(unittest.TestCase):
    def test_qwen_edge_wins_even_when_user_is_idle(self):
        proposal = EventProposal(
            request_id="qwen-1",
            current_node_id="scene-0",
            edge_id="edge-0",
            event_id="event-0",
            confidence=0.97,
            observations=("visible-0",),
            evidence=("the authored event is visible",),
            based_on_chunk=7,
        )

        decision = resolve_live_director_decision(
            context(),
            proposal,
            idle_seconds=12.0,
        )

        self.assertIs(decision.proposal, proposal)
        self.assertEqual(decision.source, "qwen")

    def test_qwen_no_event_keeps_scene_before_five_seconds(self):
        decision = resolve_live_director_decision(
            context(),
            None,
            idle_seconds=4.999,
            idle_advance_seconds=5.0,
        )

        self.assertIsNone(decision.proposal)
        self.assertEqual(decision.source, "qwen_no_event")

    def test_minimum_scene_dwell_holds_qwen_and_idle_transition(self):
        proposal = EventProposal(
            request_id="qwen-early",
            current_node_id="scene-0",
            edge_id="edge-0",
            event_id="event-0",
            confidence=0.99,
            observations=("visible-0",),
            based_on_chunk=7,
        )

        decision = resolve_live_director_decision(
            context(),
            proposal,
            idle_seconds=20.0,
            scene_seconds=29.9,
            minimum_scene_seconds=30.0,
        )

        self.assertIsNone(decision.proposal)
        self.assertEqual(decision.source, "minimum_scene_dwell")

        released = resolve_live_director_decision(
            context(),
            proposal,
            idle_seconds=20.0,
            scene_seconds=30.0,
            minimum_scene_seconds=30.0,
        )
        self.assertIs(released.proposal, proposal)
        self.assertEqual(released.source, "qwen")

    def test_qwen_no_event_advances_unique_edge_at_five_seconds(self):
        decision = resolve_live_director_decision(
            context(),
            None,
            idle_seconds=5.0,
            idle_advance_seconds=5.0,
            idle_request_id="idle-1",
        )

        proposal = decision.proposal
        self.assertIsNotNone(proposal)
        self.assertEqual(decision.source, "idle_timeout")
        self.assertEqual(proposal.request_id, "idle-1")
        self.assertEqual(proposal.edge_id, "edge-0")
        self.assertEqual(proposal.event_id, "event-0")
        self.assertEqual(proposal.confidence, 1.0)
        self.assertEqual(proposal.observations, ())
        self.assertEqual(proposal.based_on_chunk, 7)

    def test_continuous_input_cannot_deadlock_a_linear_scene(self):
        decision = resolve_live_director_decision(
            context(),
            None,
            idle_seconds=0.1,
            idle_advance_seconds=5.0,
            scene_seconds=12.0,
            linear_advance_seconds=12.0,
        )

        self.assertEqual(decision.source, "scene_timeout")
        self.assertEqual(decision.proposal.edge_id, "edge-0")
        self.assertTrue(decision.proposal.request_id.startswith("scene-timeout-"))

    def test_timeout_stages_authored_cue_instead_of_faking_observation(self):
        decision = resolve_live_director_decision(
            context(lead_in=True),
            None,
            idle_seconds=5.0,
        )

        self.assertEqual(decision.proposal.intent, ProposalIntent.STAGE)
        self.assertEqual(decision.proposal.observations, ())
        self.assertEqual(decision.proposal.edge_id, "edge-0")

    def test_timeout_cannot_replace_authored_trigger_with_fake_evidence(self):
        for trigger in (
            "visual_observation", "player_action", "objective_complete",
            "control_instruction", "ending", "automatic",
        ):
            for observations in ((), ("door_open",)):
                if trigger == "automatic" and not observations:
                    continue
                with self.subTest(trigger=trigger, observations=observations):
                    decision = resolve_live_director_decision(
                        context(trigger_type=trigger, observations=observations),
                        None, idle_seconds=30.0, scene_seconds=30.0,
                    )
                    self.assertIsNone(decision.proposal)
                    self.assertEqual(decision.source, "awaiting_authored_trigger")

    def test_timeout_cannot_commit_an_active_lead_in_without_visual_evidence(self):
        decision = resolve_live_director_decision(
            context(lead_in=True, active_edge_id="edge-0"),
            None,
            idle_seconds=30.0,
            scene_seconds=30.0,
        )

        self.assertIsNone(decision.proposal)
        self.assertEqual(decision.source, "lead_in_waiting_for_cue")

    def test_scene_timeout_never_guesses_at_branch(self):
        decision = resolve_live_director_decision(
            context(edges=2),
            None,
            idle_seconds=0.1,
            scene_seconds=12.0,
        )

        self.assertIsNone(decision.proposal)
        self.assertEqual(decision.source, "idle_ambiguous")

    def test_idle_override_never_guesses_at_branch(self):
        decision = resolve_live_director_decision(
            context(edges=2),
            None,
            idle_seconds=30.0,
        )

        self.assertIsNone(decision.proposal)
        self.assertEqual(decision.source, "idle_ambiguous")

    def test_idle_override_stops_at_terminal_node(self):
        decision = resolve_live_director_decision(
            context(edges=0),
            None,
            idle_seconds=30.0,
        )

        self.assertIsNone(decision.proposal)
        self.assertEqual(decision.source, "idle_ambiguous")

    def test_idle_override_can_use_fresh_host_chunk(self):
        decision = resolve_live_director_decision(
            context(),
            None,
            idle_seconds=5.0,
            idle_advance_seconds=5.0,
            idle_based_on_chunk=37,
        )

        self.assertEqual(decision.source, "idle_timeout")
        self.assertEqual(decision.proposal.based_on_chunk, 37)
        self.assertEqual(decision.proposal.request_id, "idle-timeout-scene-0-37")

    def test_idle_host_chunk_cannot_precede_observation(self):
        observed = context()
        with self.assertRaisesRegex(ValueError, "cannot precede"):
            resolve_live_director_decision(
                observed,
                None,
                idle_seconds=5.0,
                idle_based_on_chunk=observed.chunk_id - 1,
            )

    def test_rejects_invalid_scene_timeout_values(self):
        with self.assertRaisesRegex(ValueError, "scene_seconds"):
            resolve_live_director_decision(
                context(), None, idle_seconds=0.0, scene_seconds=-0.1
            )
        with self.assertRaisesRegex(ValueError, "linear_advance_seconds"):
            resolve_live_director_decision(
                context(), None, idle_seconds=0.0, linear_advance_seconds=0.0
            )
        with self.assertRaisesRegex(ValueError, "minimum_scene_seconds"):
            resolve_live_director_decision(
                context(), None, idle_seconds=0.0, minimum_scene_seconds=-0.1
            )


class LiveDirectorControllerIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.graph = StoryGraph.from_dict(
            {
                "schema_version": 1,
                "story_id": "linear-live-story",
                "initial_node_id": "scene-0",
                "nodes": [
                    {"id": "scene-0", "prompt": "A dark storage room."},
                    {"id": "scene-1", "prompt": "A red emergency corridor."},
                ],
                "edges": [
                    {
                        "id": "edge-0",
                        "source": "scene-0",
                        "target": "scene-1",
                        "transition_mode": "prompt_only",
                        "event_id": "escape_started",
                        "required_observations": [],
                        "required_state": {},
                        "trigger_type": "automatic",
                        "min_confidence": 0.95,
                    }
                ],
            }
        )

    def test_fake_qwen_no_event_then_idle_override_applies_next_prompt(self):
        controller = StoryController(self.graph)
        pipe = FakePipe()
        session = FakeSession(chunk_id=7)
        controller.bind_session(pipe, FakeSession(chunk_id=0))
        context = controller.director_context(chunk_id=7)
        qwen = ReplayDirector([])

        qwen_proposal = asyncio.run(qwen.propose(context))
        before_timeout = resolve_live_director_decision(
            context,
            qwen_proposal,
            idle_seconds=4.9,
        )
        self.assertIsNone(before_timeout.proposal)
        self.assertIsNone(controller.apply_next(pipe, session))

        after_timeout = resolve_live_director_decision(
            context,
            qwen_proposal,
            idle_seconds=5.1,
        )
        controller.submit(after_timeout.proposal)
        applied = controller.apply_next(pipe, session)

        self.assertEqual(applied.status, "applied")
        self.assertEqual(applied.target_node_id, "scene-1")
        self.assertEqual(
            pipe.applied_prompts,
            ["encoded:A red emergency corridor."],
        )
        self.assertEqual(controller.engine.state.current_node_id, "scene-1")


class FakeSession:
    def __init__(self, *, chunk_id):
        self.chunk_id = chunk_id


class FakePipe:
    def __init__(self):
        self.applied_prompts = []

    def session_prepare_prompt(self, _session, prompt):
        return f"encoded:{prompt}"

    def session_apply_prepared_prompt(self, _session, prompt):
        self.applied_prompts.append(prompt)


if __name__ == "__main__":
    unittest.main()
