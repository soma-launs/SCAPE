import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scape_story import (
    BedrockQwenStoryGraphGenerator,
    StoryGraph,
    StoryGraphGenerationError,
    story_graph_generation_schema,
)
from scape_story.source_ingest import extract_main_text
from scripts.generate_story_graph_from_text import anchor_manifest, graph_to_dict, parse_args


def valid_graph():
    metadata = {
        "title": "Arrival",
            "narrative_order": 1,
            "story_role": "opening",
            "player_goal": "approach the forest exit",
        "location": "Site-22",
        "characters": ["Pietro Wilson"],
        "objects": ["damaged exclusion suit"],
        "atmosphere": "sterile and ominous",
        "source_basis": "A damaged suit is recovered with a body inside.",
    }
    return {
        "schema_version": 1,
        "story_id": "model-owned-id",
        "initial_node_id": "site_22_recovery",
        "nodes": [
            {
                "id": "site_22_recovery",
                "prompt": (
                    "A sterile underground containment chamber surrounds a damaged "
                    "mechanical suit under cold white lights."
                ),
                "anchor_path": None,
                "metadata": metadata,
            },
            {
                "id": "forest_escape",
                "prompt": (
                    "Move through a dark redwood forest while distant fires stain "
                    "the night sky."
                ),
                "anchor_path": None,
                "metadata": {**metadata, "title": "Escape", "narrative_order": 2},
            },
        ],
        "edges": [
            {
                "id": "recovery_to_escape",
                "source": "site_22_recovery",
                "target": "forest_escape",
                "transition_mode": "prompt_only",
                "event_id": "leave_site",
                "required_observations": [],
                "required_state": {},
                "trigger_type": "automatic",
                "min_confidence": 0.8,
                "lead_in": {
                    "prompts": [
                        "A dim red forest glow appears beyond the chamber exit.",
                        "The forest exit opens beneath a strong red night glow.",
                    ],
                    "stage_interval_chunks": 2,
                    "timeout_chunks": 12,
                    "min_confidence": 0.55,
                },
            }
        ],
    }


class FakeBedrockClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def converse(self, **request):
        self.calls.append(request)
        return {
            "output": {
                "message": {"content": [{"text": json.dumps(self.payload)}]}
            },
            "usage": {"inputTokens": 5000, "outputTokens": 1000},
            "ResponseMetadata": {"RequestId": "graph-request"},
        }


class StoryGraphGenerationTest(unittest.TestCase):
    def test_cli_defaults_to_prompt_only_and_accepts_legacy_mode(self):
        argv = [
            "generate_story_graph_from_text.py", "--input", "story.txt",
            "--story-id", "story",
        ]
        with patch("sys.argv", argv):
            self.assertEqual(parse_args().anchor_transition_mode, "prompt_only")
        with patch("sys.argv", argv + ["--anchor-transition-mode", "prompt_keep_recent"]):
            self.assertEqual(parse_args().anchor_transition_mode, "prompt_keep_recent")

    def test_serialized_graph_without_background_prompt_reloads(self):
        graph = StoryGraph.from_dict(valid_graph())
        self.assertIsNone(graph_to_dict(graph)["background_prompt"])
        StoryGraph.from_dict(graph_to_dict(graph))

    def test_serialization_preserves_background_prompt(self):
        payload = valid_graph()
        payload["background_prompt"] = (
            "A first-person concrete stairwell under a cold flood lamp."
        )
        payload["edges"][0]["lead_in"].update(
            {
                "stage_after_seconds": [0, 8],
                "timeout_seconds": None,
                "idle_acceleration": {
                    "after_seconds": 5,
                    "multiplier": 4,
                },
            }
        )
        graph = StoryGraph.from_dict(payload)

        serialized = graph_to_dict(graph)

        self.assertEqual(
            serialized["background_prompt"],
            payload["background_prompt"],
        )
        self.assertEqual(
            serialized["edges"][0]["lead_in"]["prompts"],
            payload["edges"][0]["lead_in"]["prompts"],
        )
        self.assertEqual(
            serialized["edges"][0]["lead_in"]["stage_after_seconds"],
            [0.0, 8.0],
        )
        self.assertEqual(
            serialized["edges"][0]["lead_in"]["idle_acceleration"],
            {"after_seconds": 5.0, "multiplier": 4.0},
        )

    def test_schema_uses_bedrock_supported_constraints(self):
        schema = story_graph_generation_schema()
        serialized = json.dumps(schema)
        for unsupported in ("minLength", "maxLength", "minimum", "maximum"):
            self.assertNotIn(f'"{unsupported}"', serialized)
        lead_in = schema["properties"]["edges"]["items"]["properties"][
            "lead_in"
        ]["anyOf"][0]
        self.assertIn("stage_after_seconds", lead_in["required"])
        self.assertIn("timeout_seconds", lead_in["required"])
        self.assertIn("idle_acceleration", lead_in["required"])
        edge = schema["properties"]["edges"]["items"]
        self.assertIn("hint", edge["required"])
        self.assertIn({"type": "null"}, edge["properties"]["hint"]["anyOf"])

    def test_builds_full_text_structured_output_request(self):
        client = FakeBedrockClient(valid_graph())
        generator = BedrockQwenStoryGraphGenerator(
            client,
            minimum_nodes=2,
            maximum_nodes=4,
            granularity="investigation_step",
        )

        graph = generator.generate(
            "A full long story.",
            story_id="scp-5000-experiment",
            title="SCP-5000 — Why?",
            source_url="https://scp-wiki.wikidot.com/scp-5000",
        )

        self.assertEqual(graph.story_id, "scp-5000-experiment")
        self.assertEqual(
            tuple(node.anchor_path for node in graph.nodes.values()),
            (None, None),
        )
        self.assertEqual(
            graph.edges["recovery_to_escape"].transition_mode.value,
            "prompt_only",
        )
        request = client.calls[0]
        prompt = request["messages"][0]["content"][0]["text"]
        self.assertIn("A full long story.", prompt)
        self.assertIn("Create 2 to 4 scene nodes", prompt)
        self.assertIn("Use investigation-step granularity", prompt)
        self.assertIn("trying a particular door", prompt)
        self.assertIn("visible in the SOURCE node", prompt)
        self.assertEqual(
            request["outputConfig"]["textFormat"]["type"],
            "json_schema",
        )
        self.assertEqual(generator.last_call.node_count, 2)
        self.assertEqual(generator.last_call.bedrock_request_id, "graph-request")

    def test_host_overwrites_untrusted_model_anchor_paths(self):
        payload = valid_graph()
        payload["nodes"][0]["anchor_path"] = "/tmp/untrusted.png"
        generator = BedrockQwenStoryGraphGenerator(
            FakeBedrockClient(payload),
            anchor_dir="scene-anchors/v1",
            anchor_transition_mode="anchor_keep_kv",
        )

        graph = generator.generate("story", story_id="anchored")

        self.assertEqual(
            graph.nodes["site_22_recovery"].anchor_path,
            "scene-anchors/v1/site_22_recovery.png",
        )
        self.assertEqual(
            graph.edges["recovery_to_escape"].transition_mode.value,
            "anchor_keep_kv",
        )

    def test_explicit_legacy_modes_preserve_node_anchor_contract(self):
        for mode in ("prompt_keep_recent", "anchor_keep_kv", "anchor_reset_kv"):
            with self.subTest(mode=mode):
                graph = BedrockQwenStoryGraphGenerator(
                    FakeBedrockClient(valid_graph()),
                    anchor_transition_mode=mode,
                ).generate("story", story_id="legacy")
                self.assertEqual(
                    tuple(node.anchor_path for node in graph.nodes.values()),
                    ("anchors/site_22_recovery.png", "anchors/forest_escape.png"),
                )
                self.assertEqual(
                    graph.edges["recovery_to_escape"].transition_mode.value,
                    mode,
                )

    def test_rejects_anchor_directory_escape(self):
        with self.assertRaisesRegex(ValueError, "inside the StoryGraph"):
            BedrockQwenStoryGraphGenerator(
                FakeBedrockClient(valid_graph()), anchor_dir="../outside"
            )

    def test_prompt_only_discards_untrusted_model_anchor_path(self):
        payload = valid_graph()
        payload["nodes"][0]["anchor_path"] = "/tmp/untrusted.png"
        graph = BedrockQwenStoryGraphGenerator(
            FakeBedrockClient(payload), anchor_transition_mode="prompt_only"
        ).generate("story", story_id="prompt-only")
        self.assertTrue(all(node.anchor_path is None for node in graph.nodes.values()))
        self.assertTrue(all(
            edge.transition_mode.value == "prompt_only"
            for edge in graph.edges.values()
        ))

    def test_rejects_nonportable_node_id_before_assigning_anchor(self):
        payload = valid_graph()
        payload["nodes"][0]["id"] = "../escape"
        payload["initial_node_id"] = "../escape"
        payload["edges"][0]["source"] = "../escape"
        generator = BedrockQwenStoryGraphGenerator(FakeBedrockClient(payload))

        with self.assertRaisesRegex(StoryGraphGenerationError, "portable"):
            generator.generate("story", story_id="test")

    def test_anchor_manifest_reports_missing_and_present_assets(self):
        graph = BedrockQwenStoryGraphGenerator(
            FakeBedrockClient(valid_graph()),
            anchor_transition_mode="prompt_keep_recent",
        ).generate("story", story_id="manifest")
        with tempfile.TemporaryDirectory() as directory:
            graph_dir = Path(directory)
            anchors = graph_dir / "anchors"
            anchors.mkdir()
            (anchors / "site_22_recovery.png").touch()

            manifest = anchor_manifest(graph, graph_dir)

        self.assertTrue(manifest["all_nodes_have_anchor_paths"])
        self.assertFalse(manifest["all_anchor_files_exist"])
        self.assertTrue(manifest["anchors"][0]["exists"])
        self.assertFalse(manifest["anchors"][1]["exists"])

    def test_prompt_only_manifest_requires_no_node_images(self):
        graph = BedrockQwenStoryGraphGenerator(
            FakeBedrockClient(valid_graph())
        ).generate("story", story_id="prompt-only")
        with tempfile.TemporaryDirectory() as directory:
            manifest = anchor_manifest(graph, Path(directory))
        self.assertFalse(manifest["all_nodes_have_anchor_paths"])
        self.assertTrue(manifest["all_anchor_files_exist"])
        self.assertTrue(all(item["anchor_path"] is None for item in manifest["anchors"]))

    def test_default_scene_mode_selects_rollout_highlights(self):
        generator = BedrockQwenStoryGraphGenerator(
            FakeBedrockClient(valid_graph())
        )

        request = generator.build_request(
            "A long document with many minor events.",
            story_id="highlight-test",
        )
        prompt = request["messages"][0]["content"][0]["text"]

        self.assertEqual(generator.minimum_nodes, 6)
        self.assertEqual(generator.maximum_nodes, 10)
        self.assertIn("highlight-rollout granularity", prompt)
        self.assertIn("Merge adjacent exposition", prompt)
        self.assertIn("roughly five or more seconds", prompt)
        self.assertIn("one linear highlight path", prompt)

    def test_focus_beats_are_distinct_trusted_requirements(self):
        generator = BedrockQwenStoryGraphGenerator(
            FakeBedrockClient(valid_graph()),
            minimum_nodes=2,
            maximum_nodes=2,
            focus_beats=(
                "the creature emerges with its mouth closed",
                "the jaw opens before the final strike",
            ),
        )

        request = generator.build_request("story", story_id="focus-test")
        prompt = request["messages"][0]["content"][0]["text"]

        self.assertIn("each of these source-grounded visual beats", prompt)
        self.assertIn("Do not merge adjacent entries", prompt)
        self.assertIn("the creature emerges with its mouth closed", prompt)
        self.assertIn("the jaw opens before the final strike", prompt)

    def test_rejects_unknown_granularity(self):
        with self.assertRaisesRegex(ValueError, "granularity"):
            BedrockQwenStoryGraphGenerator(
                FakeBedrockClient(valid_graph()),
                granularity="chapter",
            )

    def test_rejects_runtime_invalid_edge_reference(self):
        payload = valid_graph()
        payload["edges"][0]["target"] = "invented_node"
        generator = BedrockQwenStoryGraphGenerator(FakeBedrockClient(payload))

        with self.assertRaisesRegex(StoryGraphGenerationError, "unknown target"):
            generator.generate("story", story_id="test")

    def test_extracts_only_article_text(self):
        html = """
        <html><body>
          <nav>Global navigation</nav>
          <div id="page-content">
            <h1>SCP-5000</h1>
            <p>First paragraph.<br>Second line.<img src="ignored.png"></p>
            <script>secret_script()</script>
            <div class="page-rate-widget-box">rating +5000</div>
            <blockquote>Recovered log.</blockquote>
          </div>
          <footer>Site footer</footer>
        </body></html>
        """

        text = extract_main_text(html)

        self.assertIn("SCP-5000", text)
        self.assertIn("First paragraph.", text)
        self.assertIn("Second line.", text)
        self.assertIn("Recovered log.", text)
        self.assertNotIn("Global navigation", text)
        self.assertNotIn("secret_script", text)
        self.assertNotIn("rating +5000", text)
        self.assertNotIn("Site footer", text)


if __name__ == "__main__":
    unittest.main()


class LeadInScheduleFitTest(unittest.TestCase):
    def test_schedule_gets_one_stage_time_per_prompt(self):
        from scape_story.graph_generation import _fit_lead_in_schedules

        raw = {"edges": [
            {"lead_in": {"prompts": ["a", "b"], "stage_after_seconds": [0, 8, 13]}},
            {"lead_in": {"prompts": ["a", "b", "c"], "stage_after_seconds": [0]}},
            {"lead_in": None},
        ]}
        _fit_lead_in_schedules(raw)
        self.assertEqual(raw["edges"][0]["lead_in"]["stage_after_seconds"], [0, 8])
        self.assertEqual(raw["edges"][1]["lead_in"]["stage_after_seconds"], [0, 5, 10])
