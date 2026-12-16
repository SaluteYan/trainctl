"""Video indexing and retrieval must preserve export provenance."""
from datetime import datetime, timezone
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import journal
import trainctl
import videos
import view
import worker


class ExportTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.state = self.root / "state"
        self.active = self.state / "projects"
        self.folder = self.root / "logs" / "example" / "demo_videos"
        self.folder.mkdir(parents=True)
        self.file = self.folder / "paired.mp4"
        self.file.write_bytes(b"example")
        os.utime(self.file, (100, 100))
        profile = self.active / "demo" / "project.json"
        profile.parent.mkdir(parents=True)
        worker.write_json(profile, dict(id="demo", shared_origin="h", hosts={
            "h": dict(storage=str(self.folder.parent/"trainctl"), repo=str(self.root/"repo"), ssh="test")}))
        for context in (patch.object(worker, "SHARED", self.root),
                        patch.multiple(trainctl, STATE=self.state, ACTIVE=self.active)):
            context.start()
            self.addCleanup(context.stop)

        self.parent = dict(id="train", project="demo", status="completed", job_id="11")
        self.old = self.job(12, 10)
        self.new = self.job(13, 99)
        self.jobs = {job["id"]: job for job in (self.old, self.new)}

    def job(self, job_id, start):
        def stamp(n):
            return datetime.fromtimestamp(n, timezone.utc).isoformat()
        return dict(id=f"slurm-test-{job_id}", job_id=str(job_id), job_name="video-11",
                    status="completed", remote_directory=str(self.folder), submitted_at=stamp(start-1),
                    actual_started_at=stamp(start), actual_ended_at=stamp(start+5))

    def rows(self):
        jobs = journal.external_records(self.state, self.active, [self.parent], self.jobs)
        return journal.combine(self.state, [self.parent, *jobs])

    def test_reused_directory_only_attributes_matching_export(self):
        catalog = videos.index(self.state, self.jobs, {})
        self.assertEqual(len(catalog), 1)
        worker.write_json(self.state/"linked-videos.json", catalog)
        parent, previous, latest = self.rows()
        self.assertNotIn("linked_videos", previous)
        self.assertEqual(previous["newer_export"]["id"], latest["id"])
        self.assertEqual(parent["linked_videos"], latest["linked_videos"])
        item, = latest["linked_videos"]
        self.assertFalse(videos.cache_path(self.state, item).exists())
        self.assertFalse(view.overview_record(self.state, parent)["artifacts"][0]["local"])
        with patch.object(trainctl, "fetch_file") as transfer:
            def copy(spec, video, target):
                target.parent.mkdir(parents=True)
                target.write_bytes(self.file.read_bytes())
            transfer.side_effect = copy
            with patch.object(trainctl, "refresh_overview"):
                path = trainctl.fetch_video(parent, item["path"])
                self.assertEqual(path, trainctl.fetch_video(latest, item["path"]))
            transfer.assert_called_once()
        self.assertTrue(view.overview_record(self.state, parent)["artifacts"][0]["local"])
        self.assertEqual(len(view.overview_record(self.state, latest)["artifacts"]), 1)
        self.new["submitted_at"] = "2099-01-01T00:00:00+00:00"
        self.assertNotIn("linked_videos", self.rows()[-1])

    def test_link_by_report_without_output_directory(self):
        self.new["remote_directory"] = ""
        folder = self.state / "mirrored-runs/demo"
        folder.mkdir(parents=True)
        worker.write_json(folder/"train.json", self.parent)
        catalog = videos.index(self.state, self.jobs, {"train": [{"videos": [str(self.file)]}]})
        item, = catalog.values()
        self.assertEqual((item["training"], item["export"]), ("train", self.new["id"]))

    def test_no_ambiguous_match_or_symlink_escape(self):
        self.jobs["slurm-test-14"] = self.job(14, 99)
        self.assertFalse(videos.index(self.state, self.jobs, {}))
        self.file.unlink()
        other = self.root / "private.mp4"
        other.write_bytes(b"private")
        self.file.symlink_to(other)
        with self.assertRaises(ValueError):
            worker.video_stat(self.file)
        with self.assertRaises(ValueError):
            worker.video_stat(other)
        with self.assertRaises(ValueError):
            trainctl.fetch_video(self.new, "../private.mp4")

    def test_overwritten_file_is_not_fetched(self):
        item, = videos.index(self.state, self.jobs, {}).values()
        stream = BytesIO()
        worker.export_video(item, stream)
        self.assertEqual(stream.getvalue(), b"example")
        self.file.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            worker.export_video(item, BytesIO())

    def test_worktree_exports_play_from_both_firefox_records(self):
        catalog = videos.index(self.state, self.jobs, {"train": [{"videos": [str(self.file)]}]})
        worker.write_json(self.state / "linked-videos.json", catalog)
        rows = self.rows()
        parent, _, latest = rows
        item, = latest["linked_videos"]
        target = videos.cache_path(self.state, item)
        profile = self.active / "demo/project.json"
        tree = self.root / "worktree"
        worker.write_json(profile, dict(worker.read_json(profile), worktrees={"topic": {"local": str(tree)}}))
        source = tree / "videos/export/paired.mp4"
        source.parent.mkdir(parents=True)
        source.write_bytes(self.file.read_bytes())
        manifest = source.with_name("eval_videos.json")
        report = dict(run_id="train", videos=[dict(file=source.name)])
        worker.write_json(manifest, report)
        videos.cache_local_exports(self.state, self.active, rows)
        self.assertFalse(target.exists())  # Different timestamp, same filename and length.
        os.utime(source, (100, 100))
        worker.write_json(manifest, dict(report, run_id="different-training"))
        videos.cache_local_exports(self.state, self.active, rows)
        self.assertFalse(target.exists())
        worker.write_json(manifest, report)
        videos.cache_local_exports(self.state, self.active, rows)
        self.assertEqual(target.read_bytes(), b"example")
        self.assertFalse(target.samefile(source))
        source.write_bytes(b"changed")
        videos.cache_local_exports(self.state, self.active, rows)
        self.assertEqual(target.read_bytes(), b"example")
        runs = [view.overview_record(self.state, row) for row in (parent, latest)]
        firefox = self.root / "firefox"
        view.publish_firefox(self.state, firefox, ["demo"], runs)
        for run in runs:
            clip, = run["artifacts"]
            self.assertTrue(clip["local"])
            relative = clip.get("location") or f'projects/demo/runs/{run["id"]}/files/{clip["name"]}'
            self.assertTrue((firefox / relative).samefile(target))

    def test_manifest_cannot_link_outside_video_folder(self):
        tree = self.root / "project"
        folder = tree / "videos"
        folder.mkdir(parents=True)
        worker.write_json(folder / "eval.json", dict(run_id="train", videos=[
            dict(file="../secret.mp4"), dict(file="/tmp/secret.mp4"), dict(file="secrets.json")]))
        self.assertEqual(list(videos.local_exports({"root": str(tree)})), [])
