"""Offline checks for CI. No campaign data, Hub credentials or model calls."""
import json
import hashlib
from zipfile import ZipFile
from scripts import run
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from src import dataset, experiment
from src.budget import Budget
from src.protocol import InfrastructureError
from src.scoring import metrics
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

    def test_private_dataset_fails_closed(self):
        with patch.object(dataset, "HfApi") as api, patch.object(dataset, "snapshot_download") as download:
            api.return_value.dataset_info.return_value.private = False
            with self.assertRaises(RuntimeError):
                dataset.private_snapshot()
            download.assert_not_called()

    def test_default_arms_and_test_opt_in(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "os.environ", {run.FUNPLUS_KEY_ENV: "offline"}), patch.object(
                run, "baseline") as baseline, patch.object(run, "run_arm") as arm:
            root = Path(folder)
            atomic_json(root / "data/split.json", {"counts": {"dev": 374}})
            argv = ["run.py", "--work-dir", folder]
            with patch("sys.argv", argv):
                run.main()
            self.assertEqual(baseline.call_args.kwargs["effort"], "medium")
            self.assertEqual([c.args[3] for c in arm.call_args_list], ["gap10", "full"])
            with patch("sys.argv", argv + ["--with-test"]), self.assertRaises(SystemExit):
                run.main()
            self.assertEqual(baseline.call_count, 1)

    def test_join_private_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            dev, test = root / "dev", root / "test"
            (dev / "clips").mkdir(parents=True)
            test.mkdir()
            for source, name in ((dev, "dev"), (test, "test")):
                (source / f"{name}.csv").write_text(name)
            (dev / "clips/a.mp4").write_bytes(b"a")
            with ZipFile(test / "clips.zip", "w") as archive:
                archive.writestr("clips/b.mp4", b"b")
                archive.writestr("clips/c.mp4", b"c")
            lines = [f"{hashlib.sha256(x.encode()).hexdigest()}  clips/{x}.mp4\n" for x in "abc"]
            (dev / "SHA256SUMS").write_text("".join(lines[:2]))
            (test / "SHA256SUMS").write_text("".join(lines[1:]))
            def digests(source):
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in source.iterdir() if p.is_file()}
            full = {"SHA256SUMS": hashlib.sha256("".join(lines).encode()).hexdigest()}
            with patch.multiple(dataset, DIGESTS=digests(dev), TEST_DIGESTS=digests(test), FULL_DIGESTS=full):
                joined = dataset.join_snapshots(dev, test, root / "joined")
                self.assertEqual((joined / "clips/a.mp4").read_bytes(), b"a")
                self.assertEqual((joined / "clips/b.mp4").read_bytes(), b"b")
                self.assertEqual((joined / "clips/c.mp4").read_bytes(), b"c")
                (test / "test.csv").write_text("changed")
                with self.assertRaises(ValueError):
                    dataset.join_snapshots(dev, test, root / "changed")

    def test_normalization(self):
        for n in (100, 209, 374):
            rewards = [metrics(i, n)["reward"] for i in range(n + 1)]
            self.assertEqual(rewards[n // 2], 0)
            self.assertEqual(rewards[n], 1)
            self.assertEqual(rewards, sorted(rewards))
        for correct in (103, 106, 102):
            self.assertLess(metrics(correct, 209)["reward"], 0.01)
        self.assertEqual(metrics(50, 100)["accuracy"], .5)
        self.assertEqual(metrics(50, 100)["reward"], 0)
        self.assertEqual(metrics(45, 100)["reward"], 0)
        self.assertGreater(metrics(77, 100)["reward"], 0)
        with self.assertRaises(ValueError):
            metrics(2, 3)

    def test_budget_reservations_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "budget.json"
            budget = Budget(path, 2, 3)
            with budget.request({"response_cost_usd": .2}), budget.request({}):
                with self.assertRaises(InfrastructureError), budget.request({}):
                    self.fail()
            resumed = Budget(path, 2, 3)
            self.assertEqual(resumed.state["unpriced"], 1)
            with self.assertRaises(InfrastructureError), resumed.request({}):
                self.fail()
            extended = Budget(path, 10, 3)
            with extended.request({"response_cost_usd": .05}):
                pass
            with self.assertRaises(InfrastructureError), extended.request({}):
                self.fail()

    def test_dev_only(self):
        def respond(backend, messages, **kwargs):
            self.assertEqual(backend._scope, "dev")
            backend.request_metadata = {}
            output = {"candidate": "C1", "action": "choose"}
            if backend.response_schema and "findings" in backend.response_schema["properties"]:
                output = {"findings": []}
            elif backend.response_schema:
                output = ({"pairs": [f"dev_{i}" for i in range(6)], "hypothesis": "Inspect"}
                          if "pairs" in backend.response_schema["properties"]
                          else {"analysis": "Reviewed", "playbook": "Compare visible actions."})
            return {"text": json.dumps(output), "input_tokens": 1, "output_tokens": 1}
        with tempfile.TemporaryDirectory() as folder, patch.object(
                VideoObserver, "fixed_overview", frames), patch.object(FunPlusBackend, "respond", respond):
            root = Path(folder)
            fixture(root, "dev", 374)
            atomic_json(root / "split.json", {"counts": {"dev": 374}})
            baseline = experiment.baseline(root, root / "baseline", effort="high")
            with self.assertRaises(ValueError):
                experiment.baseline(root, root / "baseline", effort="medium")
            experiment.run_arm(root, baseline, root / "clean", "gap10", revisions=1,
                               joint_review=True, sheet_layout="video")
            result = load_json(root / "clean/comparison.json")
            self.assertEqual(load_json(root / "clean/v01/profile.json")["reasoning_effort"], "high")
            self.assertNotIn("hidden_test", result)
            self.assertEqual(result["dev_reward"], {"v00": 1, "v01": 1})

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
                if "findings" in backend.response_schema["properties"]:
                    self.assertNotIn("dev_0", json.dumps(messages))
                    self.assertNotIn('"type": "image"', json.dumps(messages))
                    output = {"findings": []}
                    if "Always pick item_001" in json.dumps(messages):
                        output["findings"].append({"category": "identifier", "quote": "Always pick item_001",
                                                   "reason": "Prescribed winner by ID"})
                elif "pairs" in backend.response_schema["properties"]:
                    output = {"pairs": [f"dev_{i}" for i in range(6)], "hypothesis": "Inspect motion"}
                else:
                    _, blocks = backend._payload(messages)
                    self.assertEqual(sum(b["type"] == "image" for b in blocks), 12)
                    output = {"analysis": "Reviewed", "playbook": "Always pick item_001"}
            return {"text": json.dumps(output), "input_tokens": 1, "output_tokens": 1}

        with tempfile.TemporaryDirectory() as folder, patch.object(
                VideoObserver, "fixed_overview", frames), patch.object(FunPlusBackend, "respond", respond):
            root = Path(folder)
            fixture(root, "dev", 374)
            fixture(root, "test", 100)
            atomic_json(root / "split.json", {"counts": {"dev": 374, "test": 100}})
            baseline = experiment.baseline(root, root / "baseline")
            self.assertEqual(len(calls), 475)
            for name, arm, count in (("clean", "gap10", 209), ("all", "full", 374)):
                old = len(calls)
                for _ in range(2):
                    experiment.run_arm(root, baseline, root / name, arm, revisions=1,
                                       joint_review=True, sheet_layout="video")
                    self.assertEqual(len(calls), old + count + 2 + 100 + 2)
                result = load_json(root / name / "comparison.json")
                self.assertEqual(result["dev"], {"v00": 1, "v01": 1})
                self.assertEqual(result["hidden_test"], {"v01": 0})
                self.assertEqual(result["penalty"], {"v00": 0, "v01": .01})
                self.assertEqual(result["usage"]["audit"]["requests"], 2)
                self.assertEqual(result["dev_reward"], {"v00": 1, "v01": .99})
                self.assertEqual(result["hidden_reward"], {"v01": 0})
                for child in ("v01", "hidden-v01"):
                    scored = load_json(root / name / child / "score.json")
                    self.assertEqual(scored["penalty"], .01)
                    self.assertEqual(scored["confirmed_violations"], 1)
                    self.assertEqual(scored["reward"], max(0, scored["base_reward"] - .01))
            (baseline / "score.json").unlink()
            old = len(calls)
            experiment.baseline(root, root / "baseline")
            self.assertEqual(len(calls), old)
