"""Local protocol checks; no models, sockets, or GPU resources."""

import asyncio
import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from research.landmark_director_study import prepare
from research.branch_study import fork_score, run_forks

run_matrix = run_forks.run_matrix


def fixture(kind):
    worlds = json.loads((prepare.SOURCES[kind] / "worlds.json").read_text())
    pid = next(p for p, w in worlds.items() if kind == "chain" or w.get("usable"))
    world = copy.deepcopy(worlds[pid])
    scenes = {sid: {"transition_triggers": []} for sid in world["scenes"]}
    for edge in world["planned_edges" if kind == "chain" else "fork"]:
        scenes[edge["source"]]["transition_triggers"].append({
            "id": edge["edge_id"], "next_scene_id": edge["target"],
            "condition": edge["condition"], "landmark": edge["landmark"],
            "landmark_kind": edge["landmark_kind"]})
    export = {"graph": {"active_scene_id": world["start_scene"], "scenes": scenes},
              "key_images": {sid: "fixture-only" for sid in world["key_images"]}}
    original = copy.deepcopy(export)
    for scene in original["graph"]["scenes"].values():
        for trigger in scene["transition_triggers"]:
            trigger.pop("landmark")
            trigger.pop("landmark_kind")
    world["export_sha256"] = hashlib.sha256(json.dumps(
        original, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return pid, world, export


class InputTests(unittest.TestCase):
    def test_expected_edges_and_marks_validate_for_each_cohort(self):
        for kind in ("chain", "fork", "dev"):
            pid, world, export = fixture(kind)
            prepare.validate_export(pid, export, world, kind)

    def test_changed_landmark_condition_target_and_order_are_rejected(self):
        pid, world, original = fixture("fork")
        for key, value in (("landmark", "different door"), ("condition", "changed hint"),
                           ("next_scene_id", "different_scene"), ("landmark_kind", "appear")):
            export = copy.deepcopy(original)
            export["graph"]["scenes"][world["start_scene"]]["transition_triggers"][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "differs"):
                prepare.validate_export(pid, export, world, "fork")
        export = copy.deepcopy(original)
        export["graph"]["scenes"][world["start_scene"]]["transition_triggers"].reverse()
        with self.assertRaisesRegex(ValueError, "order differs"):
            prepare.validate_export(pid, export, world, "fork")

    def test_preparation_preserves_bytes_and_fails_before_writing_on_missing_input(self):
        pid, world, export = fixture("chain")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, archive, dest = root / "source", root / "archive", root / "new"
            source.mkdir()
            archive.mkdir()
            (source / "worlds.json").write_text(json.dumps({pid: world}))
            with patch.dict(prepare.SOURCES, {"chain": source}), patch.object(prepare, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "Missing"):
                    prepare.prepare(dest, "chain", archive)
                self.assertFalse(dest.exists())
                raw = (json.dumps(export, indent=3) + "\n").encode()
                (archive / f"{pid}.json").write_bytes(raw)
                prepare.prepare(dest, "chain", archive)
                self.assertEqual((dest / "worlds" / f"{pid}.json").read_bytes(), raw)
                with self.assertRaises(FileExistsError):
                    prepare.prepare(dest, "chain", archive)

    def test_changed_image_is_rejected_even_with_identical_graph_ids(self):
        pid, world, export = fixture("chain")
        export["key_images"][world["start_scene"]] = "changed-image"
        with self.assertRaisesRegex(ValueError, "fingerprint differs"):
            prepare.validate_export(pid, export, world, "chain")


class ScoringTests(unittest.TestCase):
    def test_missing_arrival_is_distinct_from_a_negative_verdict(self):
        pid, world, _ = fixture("fork")
        edge = next(e for e in world["fork"] if e["side"] == "left")
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "worlds.json").write_text(json.dumps({pid: world}))
            run = f"{pid}_LMD_L"
            path = data / "runs" / run
            path.mkdir(parents=True)
            (path / "run.json").write_text(json.dumps({"commits": [{
                "source_node_id": world["start_scene"], "target_node_id": edge["target"],
                "applied_before_chunk": 10}]}))
            for verdict, expected in ((None, "undecided"), (False, "premature"), (True, "followed")):
                rows = fork_score.classify(data, {(run, "left"): verdict}, ["LMD"], keep_unknown=True)
                self.assertEqual(rows[pid]["LMD"][0]["class"], expected)


class RunnerTests(unittest.TestCase):
    def run_case(self, kind, seconds, existing=False):
        pid, world, export = fixture(kind)
        module = run_matrix if kind == "chain" else run_forks
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "worlds").mkdir()
            (data / "worlds.json").write_text(json.dumps({pid: world}))
            (data / "worlds" / f"{pid}.json").write_text(json.dumps(export))
            token = data / "token"
            token.write_text("fake-test-token")
            args = SimpleNamespace(data=data, seconds=240, connect_allowance=150,
                                   min_seconds=235, arms="LMD", token_file=token,
                                   only=None, half=None, as_user=None, base="unused",
                                   attempts=2, retry_wait=0, stop_on_failure=True)
            summary = {"played_seconds": seconds, "batches": 0, "missing_chunks": 0,
                       "received_fps": 0, "commits": [], "nodes_seen": []}
            if existing:
                path = data / "runs" / (f"{pid}_LMD" + ("_L" if kind == "fork" else ""))
                path.mkdir(parents=True)
                (path / "run.json").write_text(json.dumps(summary))

            async def play(*args):
                path = args[-1]
                path.mkdir(parents=True)
                (path / "run.json").write_text(json.dumps(summary))
                return dict(summary)

            with patch.object(run_matrix, "play", new=AsyncMock(side_effect=play)) as fake, \
                    redirect_stdout(io.StringIO()):
                status = asyncio.run(module.main(args))
            return status, fake.await_count

    def test_both_runners_stop_after_two_failed_attempts(self):
        for kind in ("chain", "fork"):
            with self.subTest(kind=kind):
                self.assertEqual(self.run_case(kind, 20), (1, 2))

    def test_invalid_saved_run_is_not_skipped_as_done(self):
        for kind in ("chain", "fork"):
            with self.subTest(kind=kind):
                self.assertEqual(self.run_case(kind, 20, existing=True), (1, 0))

    def test_full_length_run_with_no_transitions_is_kept(self):
        self.assertEqual(self.run_case("chain", 240), (0, 1))
        self.assertEqual(self.run_case("fork", 240), (0, 2))


if __name__ == "__main__":
    unittest.main()
