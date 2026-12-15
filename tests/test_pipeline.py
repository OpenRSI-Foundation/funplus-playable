"""Offline checks for CI. No campaign data, Hub credentials or model calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from src import dataset, experiment
from src.protocol import atomic_json, load_json
from src.provider import FunPlusBackend
from src.video import VideoObserver


def fixture(root, scope, size):
    path = root / scope
    path.mkdir()
    candidates = []
    for name in ("a", "b"):
        (path / f"{name}.mp4").write_bytes(b"placeholder")
        candidates.append(dict(candidate_id=name, video=f"{name}.mp4", width=390,
                               height=844, fps_num=30, fps_den=1, frame_count=30, duration_ms=1000))
    groups = [{"group_id": f"{scope}_{i}", "candidates": candidates} for i in range(size)]
    atomic_json(path / "manifest.json", dict(schema_version=6, candidate_order="fixed", groups=groups))
    atomic_json(path / "answers.json", dict(schema_version=6, groups={
        g["group_id"]: {"winners": ["a" if scope == "dev" else "b"]} for g in groups}))
    if scope == "dev":
        atomic_json(path / "pair_statistics.json", {"groups": {
            g["group_id"]: {"clean": i < 209, "absolute_gap_pp": "12" if i < 209 else "8"}
            for i, g in enumerate(groups)}})


def frames(observer, alias, budget):
    assert budget == 15
    path = observer.scratch_root / f"{alias}.png"
    Image.new("RGB", (8, 8)).save(path)
    return [{"time_ms": t, "path": str(path)} for t in (0, 500)]


class Pipeline(unittest.TestCase):
    def test_public_dataset_without_credentials(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(
                dataset, "get_stored_tokens", return_value={}), patch.object(dataset, "HfApi") as api:
            info = api.return_value.dataset_info.return_value
            info.private = False
            info.sha = "public-revision"
            self.assertEqual(dataset.snapshot(check_only=True), info.sha)
            api.assert_called_once_with(token=False)

    def test_token_priority(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(
                dataset, "get_stored_tokens", return_value={"funplus-playable": "project"}):
            self.assertEqual(dataset.hub_token(), "project")
            with patch.dict("os.environ", {"HF_TOKEN": "job"}):
                self.assertEqual(dataset.hub_token(), "job")

    def test_shared_baseline_review_and_resume(self):
        calls = []

        def respond(backend, messages, **kwargs):
            backend.request_metadata = {}
            calls.append(backend._scope)
            if backend.response_schema is None:
                output = {"action": "choose", "candidate": "C1"}
            else:
                self.assertEqual(backend._scope, "dev")
                self.assertNotIn("test_", json.dumps(messages))
                if "pairs" in backend.response_schema["properties"]:
                    output = {"pairs": [f"dev_{i}" for i in range(6)], "hypothesis": "Inspect motion"}
                else:
                    _, blocks = backend._payload(messages)
                    self.assertEqual(sum(b["type"] == "image" for b in blocks), 12)
                    output = {"analysis": "Reviewed", "playbook": "Compare visible actions."}
            return {"text": json.dumps(output), "input_tokens": 1, "output_tokens": 1}

        with tempfile.TemporaryDirectory() as folder, patch.object(
                VideoObserver, "fixed_overview", frames), patch.object(FunPlusBackend, "respond", respond):
            root = Path(folder)
            fixture(root, "dev", 210)
            fixture(root, "test", 2)
            atomic_json(root / "split.json", {"counts": {"dev": 210, "test": 2}})
            baseline = experiment.baseline(root, root / "baseline")
            self.assertEqual(len(calls), 212)
            for name, arm, count in (("clean", "gap10", 209), ("all", "full", 210)):
                old = len(calls)
                for _ in range(2):
                    experiment.run_arm(root, baseline, root / name, arm, revisions=1,
                                       joint_review=True, sheet_layout="video")
                    self.assertEqual(len(calls), old + count + 2 + 2)
                result = load_json(root / name / "comparison.json")
                self.assertEqual(result["dev"], {"v00": 1, "v01": 1})
                self.assertEqual(result["hidden_test"], {"v01": 0})
            (baseline / "score.json").unlink()
            old = len(calls)
            experiment.baseline(root, root / "baseline")
            self.assertEqual(len(calls), old)
