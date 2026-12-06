import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scape_story.director_replay import ReplaySettings, replay_story_director


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/director_replay_synthetic.json"


class DirectorReplayTest(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads(FIXTURE.read_text())

    def replay(self, **settings):
        return replay_story_director(self.fixture, ReplaySettings(**settings))

    def test_golden_stage_cue_commit_timeline_is_deterministic(self):
        settings = dict(duration_seconds=6, latency_seconds=0,
                        min_call_interval_seconds=0)
        replay = self.replay(**settings)
        self.assertEqual(replay, self.replay(**settings))
        controls = [event for event in replay["events"] if event["type"] == "story_control"]
        # First output is 1 frame/5 FPS=.2s. Two subsequent chunks expose
        # 8 assumed cue frames; a zero-latency observation applies at 1.8s.
        self.assertEqual([(event["code"], event["wall_seconds"]) for event in controls],
                         [("lead_in_started", 0.2), ("accepted", 1.8)])
        self.assertEqual(replay["summary"]["visited_node_ids"], ["room", "hall"])
        self.assertEqual(replay["summary"]["target_visual_success"], "not_measured")
        observed = [event for event in replay["events"]
                    if event["type"] == "director_request" and event["decision"] == "commit"]
        self.assertEqual(observed[0]["cue_exposure_video_frames"], 8)
        self.assertEqual(observed[0]["observations"], ["door_fills_view"])
        self.assertEqual([event["wall_seconds"] for event in replay["events"]],
                         sorted(event["wall_seconds"] for event in replay["events"]))

    def test_same_generated_fps_exposes_chunk_age_budget_difference(self):
        one = self.replay(chunk_size=1, latency_seconds=8)
        three = self.replay(chunk_size=3, latency_seconds=8)
        self.assertEqual(one["summary"]["control_counts"], {"stale_evidence": 5})
        self.assertEqual(one["summary"]["accepted_graph_commits"], 0)
        self.assertEqual(three["summary"]["accepted_graph_commits"], 1)
        for result in (one, three):
            self.assertAlmostEqual(result["summary"]["generated_video_frames"] /
                                   result["summary"]["simulated_wall_seconds"], 5)
        self.assertEqual(one["authored_lead_in_budgets"]["room_to_hall"]["timeout_video_frames"], 48)
        self.assertEqual(three["authored_lead_in_budgets"]["room_to_hall"]["timeout_video_frames"], 144)

    def test_age_cutoff_includes_the_observation_to_next_boundary_gap(self):
        # At 5 FPS, cs1 chunks take .8s. Evidence already has age 1 at
        # its first applicable boundary, leaving 7 chunks = 5.6s latency.
        exact = self.replay(latency_seconds=5.6, video_frames=237)
        late = self.replay(latency_seconds=5.600001, video_frames=237)
        self.assertGreater(exact["summary"]["control_counts"].get("lead_in_started", 0), 0)
        self.assertEqual(late["summary"]["control_counts"].get("lead_in_started", 0), 0)
        self.assertGreater(late["summary"]["control_counts"]["stale_evidence"], 0)

    def test_golden_missing_cue_expires_and_retries_without_committing(self):
        self.fixture["oracle"]["cue_after_stage_video_frames"] = 10000
        replay = self.replay(duration_seconds=6, latency_seconds=0,
                             min_call_interval_seconds=0)
        self.assertEqual(replay["summary"]["control_counts"], {
            "lead_in_started": 2, "lead_in_advanced": 2, "lead_in_timeout": 1,
        })
        self.assertEqual(replay["summary"]["final_node_id"], "room")

    def test_cue_commit_arriving_after_timeout_is_discarded(self):
        self.fixture["oracle"]["latency_by_decision_seconds"] = {"stage": 0, "commit": 8, "no_event": 0}
        self.fixture["graph"]["edges"][0]["lead_in"]["timeout_chunks"] = 4
        replay = self.replay(duration_seconds=6, latency_seconds=0,
                             min_call_interval_seconds=0)
        discarded = [event for event in replay["events"] if event["type"] == "discarded_stale_context"]
        self.assertEqual(len(discarded), 2)
        self.assertEqual(replay["summary"]["control_counts"]["lead_in_timeout"], 2)
        self.assertEqual(replay["summary"]["accepted_graph_commits"], 0)

    def test_real_guard_rejects_oracle_omission(self):
        self.fixture["oracle"]["omit_observations"] = True
        replay = self.replay(duration_seconds=2, latency_seconds=0,
                             min_call_interval_seconds=0)
        self.assertGreater(replay["summary"]["control_counts"]["missing_observations"], 0)
        self.assertEqual(replay["summary"]["accepted_graph_commits"], 0)

    def test_no_event_cannot_fabricate_visual_guard_but_automatic_can_advance(self):
        self.fixture["oracle"]["mode"] = "no_event"
        edge = self.fixture["graph"]["edges"][0]
        del edge["lead_in"]
        settings = dict(duration_seconds=3, latency_seconds=0, input_mode="idle")
        guarded = self.replay(**settings)
        self.assertEqual(guarded["summary"]["accepted_graph_commits"], 0)
        self.assertTrue(any(event.get("source") == "awaiting_authored_trigger"
                            for event in guarded["events"]))
        edge["trigger_type"] = "automatic"
        edge["required_observations"] = []
        automatic = self.replay(**settings)
        self.assertEqual(automatic["summary"]["accepted_graph_commits"], 1)

    def test_fixed_chunk_ms_is_explicitly_a_different_clock(self):
        replay = self.replay(duration_seconds=2, generation_chunk_ms=790)
        self.assertAlmostEqual(replay["summary"]["simulated_wall_seconds"],
                               replay["summary"]["generated_chunks"] * .790)

    def test_exact_frame_budget_matches_chunk_size_comparisons(self):
        for chunk_size in (1, 3):
            result = self.replay(chunk_size=chunk_size, video_frames=237)
            self.assertEqual(result["summary"]["generated_video_frames"], 237)
            self.assertEqual(result["summary"]["simulated_wall_seconds"], 47.4)
        with self.assertRaisesRegex(ValueError, "complete chunk"):
            ReplaySettings(chunk_size=3, video_frames=240)

    def test_fixture_and_clock_validation_fail_before_any_model_use(self):
        for changes in ({"generation_fps": 0}, {"latency_seconds": float("nan")},
                        {"chunk_size": True}, {"input_mode": "unknown"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ReplaySettings(**changes)
        with self.assertRaisesRegex(ValueError, "synthetic provenance"):
            replay_story_director({**self.fixture, "provenance": "recorded"}, ReplaySettings())
        anchor_fixture = copy.deepcopy(self.fixture)
        anchor_fixture["graph"]["nodes"][1]["anchor_path"] = "unavailable.png"
        anchor_fixture["graph"]["edges"][0]["transition_mode"] = "anchor_keep_kv"
        with self.assertRaisesRegex(ValueError, "prompt_only"):
            replay_story_director(anchor_fixture, ReplaySettings())

    def test_cli_sweep_labels_synthetic_output_and_records_fixture_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            subprocess.run([
                sys.executable, str(ROOT / "scripts/replay_story_director.py"), str(FIXTURE),
                "--chunk-sizes", "1", "3", "--latency-seconds", "0", "8",
                "--duration-seconds", "1", "--output", str(output),
            ], check=True, capture_output=True, text=True)
            report = json.loads(output.read_text())
            self.assertEqual(len(report["runs"]), 4)
            self.assertEqual(report["provenance"], "synthetic")
            self.assertEqual(report["target_visual_success"], "not_measured")
            self.assertEqual(len(report["fixture_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
