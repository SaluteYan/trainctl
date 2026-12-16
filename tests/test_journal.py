from pathlib import Path
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import bridge
import journal
import trainctl
import worker


class JournalTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.row = dict(id="run-a", project="sample", status="completed", completed_rounds=3,
                        metrics={"ep_goal_sr_pct": 25}, purpose="test", changes="input")
        self.other = dict(self.row, id="run-b", links={"baseline": ["run-a"]})

    def test_result_and_goal(self):
        self.row["targets"] = [{"metric":"ep_goal_sr_pct", "op":">=", "value":50}]
        record = journal.combine(self.root, [self.row, self.other])[0]
        self.assertEqual(record["verdict"], "未达预期")
        self.assertEqual(record["related"][0]["id"], "run-b")
        self.assertIn("25%", record["result"])
        self.assertEqual(record["status"], "completed")
        self.row["metrics"] = {}
        self.assertEqual(journal.outcome(self.row)[1], "待验证")

    def test_manual_wins_and_versions_survive(self):
        a, b = self.root / "one", self.root / "two"
        first = journal.revise(a, "run-a", {"title":"人工标题"}, "manual", [])
        bridge.import_events(b, bridge.inventory(a))
        journal.revise(b, "run-a", {"result":"自动分析"}, "ai")
        journal.revise(a, "run-a", {"title":"修订"}, "manual")
        bridge.import_events(a, bridge.inventory(b))
        row = journal.combine(a, [self.row])[0]
        self.assertTrue(row["conflict"])
        self.assertEqual(row["title"], "修订")
        self.assertEqual(row["result"], "自动分析")
        with self.assertRaises(ValueError):
            journal.revise(a, "run-a", {"title":"过期"}, "manual", [first["revision"]])
        journal.revise(a, "run-a", {"title":"合并"}, "manual", row["heads"])
        journal.revise(a, "run-a", {"title":"新建议"}, "ai")
        row = journal.combine(a, [self.row])[0]
        self.assertFalse(row["conflict"])
        self.assertEqual(row["title"], "合并")
        self.assertEqual(len(row["history"]), 5)

    def test_external_and_owner(self):
        data = "\n".join(f"{job}|{name}|{owner}|COMPLETED|host|2026-12-15T10:00:00|Unknown|Unknown|lab|/tmp|/dev/null"
                         for job, name, owner in [(15,"test","other"), (16,"tc-abcdef","mine"),
                            (17,"test_eval_21","mine"), (18,"sample","mine")])
        with patch.object(subprocess, "check_output", return_value=data):
            jobs = bridge.accounting("mine")
        self.assertEqual(len(jobs), 2)
        worker.write_json(self.root / "external-jobs.json", jobs)
        linked, orphan = journal.external_records(self.root, self.root, [dict(self.row,job_id="21")])
        self.assertEqual(linked["links"]["evaluation"], ["run-a"])
        self.assertEqual(orphan["project"], "inbox")

    def test_git_worktree_discovery(self):
        repo = self.root / "source"
        other = self.root / "experiment"
        subprocess.run(["git","init","-q",str(repo)],check=True)
        def git(*args):
            return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
        git("-c","user.name=test","-c","user.email=test@example.invalid","commit","-qm","base","--allow-empty")
        git("remote","add","origin","git@github.com:Fixture/Repo.git")
        git("worktree","add","-qb","topic/new",str(other))
        registered = self.root/"active/example"
        registered.mkdir(parents=True)
        worker.write_json(registered/"project.json",dict(id="example",root=str(repo),code_root=str(repo),
            shared_origin="host",hosts={"host":{"repo":str(repo),"storage":str(self.root)}}))
        with patch.object(trainctl,"ACTIVE",registered.parent):
            project = trainctl.project(other)
        self.assertTrue(project["discover"])
        self.assertEqual(project["repository"], "github.com/fixture/repo")
        self.assertEqual(project["worktree_branch"], "topic/new")
        self.assertEqual(worker.branch_checkout(repo,"topic/new",git("rev-parse","HEAD"),False),other)
        with self.assertRaises(ValueError):
            worker.branch_checkout(repo,"other",git("rev-parse","HEAD"),False)
        git("remote","set-url","origin","https://github.com/fixture/repo.git")
        self.assertEqual(worker.repo_identity(repo),project["repository"])
        self.assertRaises(ValueError, worker.shared_source, dict(repo=str(repo),commit="HEAD",
            adapter="command",local_commit="stale",repository=project["repository"]))

    def test_immutable_fields(self):
        for data in [{"commit":"replaced"}, {"metrics":{}}, {"verdict":"unverified"}, {"links":{"other":[]}}]:
            with self.assertRaises(ValueError):
                journal.validate(data)
        with self.assertRaises(ValueError):
            journal.revise(self.root, "../bad", {"title":"invalid"}, "manual")

    def test_eval_must_match_record(self):
        path=self.root/"projects/sample/runs/run-a/files/eval_summary.json"
        path.parent.mkdir(parents=True)
        data={"run_id":"another","eval":{"num_episodes":3,"episode_at_least_1_goal_sr_pct":66.7}}
        path.write_text(json.dumps(data))
        self.assertEqual(journal.ingest_evaluations(self.root,self.row),[])
        path.write_text(json.dumps(dict(data,run_id="run-a")))
        self.assertEqual(journal.ingest_evaluations(self.root,self.row)[0]["n"],3)

    def test_create_only_pushed_branch_in_sibling(self):
        repo = self.root / "Source"
        upstream = self.root / "upstream.git"
        subprocess.run(["git", "init", "-q", "--bare", str(upstream)], check=True)
        subprocess.run(["git", "init", "-q", str(repo)], check=True)

        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

        git("-c", "user.name=test", "-c", "user.email=test@example.invalid",
            "commit", "-qm", "base", "--allow-empty")
        git("remote", "add", "origin", str(upstream))
        git("push", "-q", "origin", "HEAD:refs/heads/topic/example")
        sha = git("rev-parse", "HEAD")
        with self.assertRaises(ValueError):
            worker.branch_checkout(repo, "topic/example", "0"*40, True)
        target = worker.branch_checkout(repo, "topic/example", sha, True)
        self.assertEqual(target, self.root / "Source-topic-example")
        self.assertEqual(worker.command("git", "rev-parse", "HEAD", cwd=target), sha)
        self.assertEqual(worker.branch_checkout(repo, "topic/example", sha, False), target)
        self.assertTrue(git("status", "--porcelain") == "")

    def test_guard_isolated_state_and_invalid_metrics(self):
        with patch.object(trainctl, "STATE", self.root), patch.object(bridge, "sync") as sync:
            trainctl.sync_journal()
            sync.assert_not_called()
        self.row["targets"] = [dict(metric="ep_goal_sr_pct", op=">=", value=10)]
        for v in (None, "20", float("nan")):
            self.row["metrics"]["ep_goal_sr_pct"] = v
            self.assertEqual(journal.outcome(self.row)[1], "待验证")

    def test_reports_match_checkpoints_exactly(self):
        rid = "20261210T123456-aaaaaaaaaaaa"
        store = self.root / "logs" / "sample"
        profile = self.root / "projects" / "sample" / "project.json"
        profile.parent.mkdir(parents=True)
        worker.write_json(profile, dict(shared_origin="h", hosts={"h": {"storage": str(store/"trainctl")}}))
        folder = store / "eval123" / "out"
        folder.mkdir(parents=True)
        report = dict(checkpoint=f"/runs/{rid}/ckpt.pt", rollout_summaries={
            "heldout": {"episode_goal_sr_pct": 75, "episodes": 4}})
        worker.write_json(folder / "eval-summary.json", report)
        worker.write_json(folder / "eval-wrong.json", dict(report, run_id=rid.replace("aaaa", "bbbb")))
        reports = bridge.reports(self.root)
        self.assertEqual(list(reports), [rid])
        self.assertEqual(reports[rid][0]["stats"][0]["rate"], 75)

    def test_finished_snapshot_wins_over_older_receipt(self):
        ident = "20261210T123456-bbbb00001111"
        original = self.root / "projects/sample/runs" / ident / "run.json"
        original.parent.mkdir(parents=True)
        ended = dict(self.row, id=ident, status="interrupted")
        queued = dict(ended, status="queued", completed_rounds=None)
        worker.write_json(original, queued)
        bridge.import_snapshots(self.root, [ended, queued])
        with patch.object(trainctl, "STATE", self.root), patch.object(trainctl, "ACTIVE", self.root/"projects"):
            record, = trainctl.records()
            self.assertEqual(record["status"], "interrupted")
            self.assertTrue(record["mirrored"])
        self.assertEqual(worker.read_json(original)["status"], "queued")
