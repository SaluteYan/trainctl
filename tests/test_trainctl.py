"""Checks specific to the training launcher, without simulation dependencies."""

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import trainctl
import worker


class TrainctlTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = TemporaryDirectory()
        self.addCleanup(self.sandbox.cleanup)
        self.root = Path(self.sandbox.name)
        for key, value in {"STATE": self.root, "ACTIVE": self.root / "projects",
                           "PLANS": self.root / "plans"}.items():
            mock = patch.object(trainctl, key, value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_activation_is_scoped_and_preserves_instructions(self):
        project_root = self.root / "project"
        project_root.mkdir()
        (project_root / "AGENTS.md").write_text("# Existing content\n")
        profile = self.root / "profile.json"
        worker.write_json(profile, {"id":"example", "hosts":{"site": {}}})
        args = Namespace(project=str(project_root), profile=str(profile))
        self.assertIsNone(trainctl.project(project_root, required=False))
        self.assertEqual(trainctl.enable(args), trainctl.enable(args))
        self.assertIsNone(trainctl.project(self.root, required=False))
        instructions = (project_root / "AGENTS.md").read_text()
        self.assertIn("# Existing content", instructions)
        self.assertEqual(instructions.count("## 训练追踪"), 1)

    def test_confirmation_must_match_plan_id(self):
        ident = "20261210T001003-65acb082daca"
        trainctl.PLANS.mkdir()
        worker.write_json(trainctl.PLANS / f"{ident}.json", {})
        args = Namespace(project=str(self.root), id=ident, confirm="different")
        with patch.object(trainctl, "remote") as remote:
            with self.assertRaisesRegex(ValueError, "确认值"):
                trainctl.start(args)
            remote.assert_not_called()

    def test_sync_writes_start_and_end_only(self):
        ident = "20261210T001005-4f97ba781216"
        spec = {"id":ident, "project":"example", "ssh":"remote", "host":"remote", "storage":"/runs"}
        started = {"id": ident, "actual_started_at": "2026-12-09T16:10:05+00:00"}
        finished = {"id":ident, "status":"failed", "completed_rounds":2,
                    "reason":"Guard triggered", "artifacts":[], "metrics":{"ep_goal_sr_pct":12},
                    "actual_ended_at":"2026-12-09T16:11:05+00:00"}
        progress = {"start":started, "end":None}
        folder = trainctl.archive_path(spec)
        with patch.object(trainctl, "remote", side_effect=[progress, OSError("offline"), progress,
                                                           {"start":started, "end":finished}]) as remote:
            self.assertEqual(trainctl.sync_plan(spec)["status"], "running")
            file = folder / "run.json"
            started_at = file.stat().st_mtime_ns
            with self.assertRaises(OSError):
                trainctl.sync_plan(spec)
            self.assertEqual(trainctl.sync_plan(spec)["status"], "running")
            self.assertEqual(file.stat().st_mtime_ns, started_at)
            self.assertEqual(trainctl.sync_plan(spec)["status"], "failed")
            self.assertIn("完成 2 轮", (folder / "summary.md").read_text())
            self.assertEqual(trainctl.sync_plan(spec)["status"], "failed")
            self.assertEqual(remote.call_count, 4)

    def test_video_classification_and_last_complete_round(self):
        training = self.root / "training"
        training.mkdir()
        (training / "representative.mp4").write_bytes(b"clip")
        (training / "metrics.jsonl").write_text(json.dumps({"iter": 55, "ep_goal_sr_pct": 17}) + "\n{")
        self.assertEqual(worker.metrics(self.root), (56, {"ep_goal_sr_pct": 17}, {"ep_goal_sr_pct": 17}))
        assets = {item["path"]: item for item in worker.artifacts(self.root)}
        self.assertTrue(assets["training/metrics.jsonl"]["light"])
        self.assertTrue(assets["training/representative.mp4"]["media"])
        self.assertFalse(assets["training/representative.mp4"]["light"])


if __name__ == "__main__":
    unittest.main()
