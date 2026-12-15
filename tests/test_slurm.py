"""Offline lab-submit and Slurm lifecycle checks. No scheduler, SSH or GPU use."""
import json
import os
import subprocess
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import trainctl
import worker
from thunderbird_host import confirmation_message


class SlurmTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        env = patch.dict(os.environ, {"PATH": str(self.bin) + ":/usr/bin:/bin", "TEST_ROOT": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        for key, val in {"STATE": self.root, "ACTIVE": self.root/"projects", "PLANS": self.root/"plans"}.items():
            mock = patch.object(trainctl, key, val)
            mock.start()
            self.addCleanup(mock.stop)
        self.stub("sinfo", 'echo "node|mixed-|none"')
        self.stub("squeue", 'cat "$TEST_ROOT/queue"')
        self.stub("sacct", 'cat "$TEST_ROOT/account"')
        self.stub("nvidia-smi", 'echo "0, GPU-abc, 9000, 1"')
        self.stub("lab-cancel", 'echo "cancelled $1"')
        self.stub("lab-submit", '''
if [ "$1" = "--dry-run" ]; then
  echo "[lab-submit] Target=node | gres=shard:3 | compute=normal(vram) | shared_MPS=ON"
  echo "[lab-submit] DRY-RUN: sbatch -w node"
else
  echo "$@" >> "$TEST_ROOT/calls"
  echo "Submitted batch job 842"
fi''')
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo/"program.py").write_text("""
import os,sys
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
assert Path(sys.argv[1]).read_text() == 'original'
print('OK')
""")
        def git(*args):
            return worker.command("git", *args, cwd=self.repo)
        git("init", "-q")
        git("add", "program.py")
        git("-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
        self.bank = self.root/"input bank.pt"
        self.bank.write_text("original")
        self.spec = {"id": "20261214T011100-abcdef012345", "project":"test", "host":"node", "ssh":"test",
                     "storage":str(self.root/"runs"), "repo":str(self.repo), "commit":git("rev-parse","HEAD"),
                     "disk_gib":0, "created_at":worker.now(), "argv":[sys.executable,"program.py",str(self.bank)],
                     "parameters":{"iterations":3}, "inputs":[str(self.bank)], "gpus":[{"index":"Slurm 分配","model":"RTX"}],
                     "slurm":{"node":"node","vram_gib":12,"mem_gib":24,"type":"C","compute":"normal","cpus":4,"time":"00:30:00"}}
        self.job = worker.run_path(self.spec)
        self.queue = self.root/"queue"
        self.account = self.root/"account"
        self.queue.write_text("842|PENDING||tc-abcdef012345|(Resources)\n")
        self.account.write_text("")
        self.spec["allocation"] = worker.preflight(self.spec)

    def stub(self, name, body):
        file = self.bin / name
        file.write_text("#!/bin/sh\nset -eu\n"+body+"\n")
        file.chmod(0o755)

    def submit(self):
        return worker.launch(self.spec, trainctl.SOURCE)

    def sync(self):
        with patch.object(trainctl, "remote", side_effect=lambda alias,op,spec: worker.collect(spec)):
            return trainctl.sync_plan(self.spec)

    def test_snapshot_and_lifecycle(self):
        self.assertFalse((self.root/"calls").exists())
        self.assertEqual(self.submit()["job_id"], "842")
        self.assertTrue(self.submit()["existing"])
        self.assertEqual(len((self.root/"calls").read_text().splitlines()), 1)
        self.assertEqual(self.sync()["status"], "queued")
        self.bank.write_text("changed")
        (self.repo/"program.py").write_text("raise RuntimeError")
        self.queue.write_text("842|RUNNING|node|tc-abcdef012345|node\n")
        env = dict(os.environ, SLURM_JOB_ID="842", SLURMD_NODENAME="node", CUDA_VISIBLE_DEVICES="0",
                   SLURM_JOB_NAME="tc-abcdef012345")
        subprocess.run(worker.slurm_args(self.spec)[-4:], cwd=self.job, env=env, check=True)
        self.queue.write_text("")
        self.account.write_text("842|COMPLETED|node|tc-abcdef012345|0:0\n")
        record = self.sync()
        self.assertEqual((record["status"], record["job_id"], record["gpus"][0]["index"]), ("completed","842",0))
        self.assertEqual((self.job/"train.log").read_text().strip(),"OK")
        self.assertEqual([a["path"] for a in record["artifacts"]], ["train.log"])

    def test_queued_running_interrupted(self):
        self.submit()
        self.assertEqual(self.sync()["status"],"queued")
        self.queue.write_text("842|RUNNING|node|tc-abcdef012345|node\n")
        worker.write_json(self.job/"start.json", {"job_id":"842","actual_started_at":worker.now()})
        self.assertEqual(self.sync()["status"],"running")
        self.queue.write_text("")
        self.account.write_text("842|TIMEOUT|node|tc-abcdef012345|1:0\n")
        self.assertEqual(self.sync()["status"],"interrupted")

    def test_cancel_verification_and_accounting(self):
        self.submit()
        with self.assertRaises(ValueError):
            worker.cancel_slurm(self.spec, "843")
        self.assertEqual(worker.cancel_slurm(self.spec, "842")["result"], "cancelled 842")
        self.queue.write_text("")
        self.account.write_text("842|CANCELLED by 1|None|tc-abcdef012345|0:0\n")
        self.assertEqual(self.sync()["status"],"interrupted")
        with self.assertRaises(ValueError):
            worker.cancel_slurm(self.spec,"842")

    def test_ambiguous_submission(self):
        self.stub("lab-submit", 'if [ "$1" = "--dry-run" ]; then echo "x | gres=shard:3 | shared_MPS=ON"; echo "[lab-submit] DRY-RUN: sbatch -w node"; else exit 1; fi')
        self.submit()
        self.queue.write_text("")
        self.assertEqual(self.sync()["status"], "unconfirmed")
        self.queue.write_text("842|PENDING||tc-abcdef012345|(Resources)\n")
        self.assertEqual(self.sync()["job_id"], "842")
        self.assertTrue(self.submit()["existing"])

    def test_changed_input_rejected(self):
        self.bank.write_text("different")
        self.assertIn("训练输入内容变化", self.submit()["declined"])
        self.assertFalse((self.root/"calls").exists())

    def test_other_job_blocked(self):
        self.submit()
        self.queue.write_text("799|RUNNING|node|tc-abcdef012345|node\n")
        with self.assertRaises(ValueError):
            worker.cancel_slurm(self.spec,"842")

    def test_drain_no_launch(self):
        self.stub("sinfo", 'echo "node|draining|waiting_upgrade"')
        self.assertIn("draining", self.submit()["declined"])
        self.assertFalse(self.job.exists())

    def test_broker_preview(self):
        self.stub("lab-submit", """echo 'x | gres=shard:3 | shared_MPS=ON'
echo '[lab-submit] DRY-RUN (broker): {"nodes":["node"]}'""")
        self.assertTrue(worker.slurm_check(self.spec)["mps"])
        self.spec["allocation"]["gres"] = "gpu:1"
        with self.assertRaises(ValueError):
            worker.slurm_check(self.spec)

    def test_mail_and_legacy_guard(self):
        self.assertIn("12 GiB", confirmation_message(self.spec)[1])
        trainctl.PLANS.mkdir()
        ident = self.spec["id"]
        del self.spec["slurm"]
        worker.write_json(trainctl.PLANS / (ident + ".json"), {"spec":self.spec, "submitted":False})
        with patch.object(trainctl, "project", return_value={"id":"test","scheduler":"lab-slurm"}), patch.object(trainctl,"remote") as remote:
            with self.assertRaisesRegex(ValueError,"旧直连"):
                trainctl.start(Namespace(project="test", id=ident, confirm=ident))
            remote.assert_not_called()


    def configure_auto(self):
        self.stub('sinfo','echo "node|mixed-|none"; echo "ada|idle|none"')
        self.stub('lab-submit', """if [ "$1" = "--dry-run" ]; then
 echo "x | gres=shard:3 | shared_MPS=ON"
 echo '[lab-submit] DRY-RUN (broker): {"nodes":["ada","node"]}'
else
 echo "Submitted batch job 842"
fi""")
        self.spec.pop("allocation")
        self.spec["submit_host"]="node"
        self.spec["slurm"].update(node="auto",eligible={
            "node":{"alias":"node","python":sys.executable,"model":"A"},
            "ada":{"alias":"A6000","python":"/usr/bin/python3","model":"Ada"}
        })
        self.spec["allocation"]=worker.preflight(self.spec)

    def test_dispatch_time_placement(self):
        self.configure_auto()
        self.assertNotIn('-w',worker.slurm_args(self.spec))
        self.assertEqual(self.spec["allocation"]["targets"],["ada","node"])
        self.assertEqual(worker.assigned_command(self.spec,"ada")[0][0],"/usr/bin/python3")
        with self.assertRaises(ValueError):
            worker.assigned_command(self.spec,"outside")
        self.assertIn("Ada", confirmation_message(self.spec)[1])
        self.assertEqual(self.submit()["job_id"],"842")
        self.assertEqual(self.sync()["host"],"auto")
        self.stub("nvidia-smi","exit 1")
        env=dict(os.environ,SLURM_JOB_ID="842",SLURM_JOB_NODELIST="ada",SLURMD_NODENAME="ada",
                 CUDA_VISIBLE_DEVICES="0",SLURM_JOB_NAME=worker.job_name(self.spec))
        subprocess.run(worker.slurm_args(self.spec)[-4:],cwd=self.job,env=env,check=True)
        self.queue.write_text("")
        self.account.write_text("842|COMPLETED|ada|tc-abcdef012345|0:0\n")
        rec=self.sync()
        self.assertEqual((rec["host"],rec["assigned_node"],rec["runtime_python"],rec["status"]),
                         ("A6000","ada","/usr/bin/python3","completed"))

    def test_candidate_change_blocks_launch(self):
        self.configure_auto()
        self.stub("lab-submit", """echo 'x | gres=shard:3 | shared_MPS=ON'
echo '[lab-submit] DRY-RUN (broker): {"nodes":["node"]}'""")
        self.assertIn("候选节点",self.submit()["declined"])

    def test_shared_checkout_input(self):
        for path in ("scripts/train_mujoco_ppo.py","dexgen/rl/ppo.py"):
            dest=self.repo/path
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text("SENTINEL = 7")
        worker.command("git","add",".",cwd=self.repo)
        worker.command("git","-c","user.name=qa","-c","user.email=qa@example.invalid","commit","-qm","version",cwd=self.repo)
        source=worker.shared_source({"repo":str(self.repo),"commit":"HEAD"})
        self.assertNotEqual(source["commit"], self.spec["commit"])
        self.assertEqual(trainctl.ast_file(source["files"],source["commit"],"dexgen/rl/ppo.py").body[0].value.value,7)
        self.assertEqual(worker.shared_source({"repo":str(self.repo),"commit":"HEAD","adapter":"command"})["files"], {})
        with self.assertRaises(ValueError):
            worker.shared_source({"repo":str(self.repo),"commit":self.spec["commit"]})

    def test_auto_mem_flags_and_mps_warning(self):
        self.assertEqual(trainctl.parse_slurm_mem("auto"), "auto")
        self.assertEqual(trainctl.parse_slurm_mem("16G"), 16)
        self.assertEqual(trainctl.parse_slurm_mem("24GiB"), 24)
        self.assertEqual(trainctl.parse_slurm_mem(12), 12)
        for bad in ("0", "-4", "abc", False):
            with self.assertRaises(ValueError):
                trainctl.parse_slurm_mem(bad)
        self.spec["slurm"].update(mem_gib="auto", cpus=2, compute="auto", strict_mem=True,
                                  extra_dirs="/shared/ext", out_dir=True)
        cmd = worker.slurm_args(self.spec)
        self.assertEqual(cmd[cmd.index("--mem") + 1], "auto")
        self.assertIn("--strict-mem", cmd)
        self.assertEqual(cmd[cmd.index("--extra-dirs") + 1], "/shared/ext")
        self.assertEqual(cmd[cmd.index("--out-dir") + 1], str(self.job / "training"))
        self.assertIn("auto（由集群弹性分配）", confirmation_message(self.spec)[1])
        self.spec.pop("allocation")
        self.stub("lab-submit", 'echo "x | gres=gpu:1 | shared_MPS=OFF"; echo "[lab-submit] DRY-RUN: sbatch -w node"')
        checked = worker.slurm_check(self.spec)
        self.assertFalse(checked["mps"])
        self.assertIn("mps_warning", checked)

    def test_symlinked_training_pool_artifacts_and_fetch(self):
        self.job.mkdir(parents=True, exist_ok=True)
        pool = self.root / "pool_pro6000_training"
        (pool / "checkpoints").mkdir(parents=True)
        (pool / "metrics.jsonl").write_text('{"iter": 0, "ep_goal_sr_pct": 55.0}\n')
        (pool / "checkpoints" / "latest.pt").write_bytes(b"ckpt")
        (pool / "expert.pt").symlink_to(self.bank)
        (self.job / "training").symlink_to(pool)
        found = {a["path"] for a in worker.artifacts(self.job)}
        self.assertEqual(found, {"training/checkpoints/latest.pt", "training/metrics.jsonl"})
        self.assertEqual(worker.file_path(self.spec, "training/checkpoints/latest.pt").read_bytes(), b"ckpt")
        with self.assertRaises(ValueError):
            worker.file_path(self.spec, "training/expert.pt")
        with self.assertRaises(ValueError):
            worker.file_path(self.spec, "../input bank.pt")

    def test_shared_project_resolution_and_plan_mirror(self):
        shared_projects = self.root / "shared/projects/DexGenProjects"
        shared_repo = shared_projects / "DexGenReproduction_MuJoCo-YanDeveloping"
        shared_repo.mkdir(parents=True)
        proj_dir = trainctl.ACTIVE / "dexgen-mujoco"
        proj_dir.mkdir(parents=True)
        worker.write_json(proj_dir / "project.json", {
            "id": "dexgen-mujoco",
            "root": "/nonexistent/local/DexGenProjects",
            "code_root": "/nonexistent/local/DexGenProjects/DexGenReproduction_MuJoCo-YanDeveloping",
            "hosts": {"5090x4": {"repo": str(shared_repo), "ssh": "5090x4", "node": "5090x4",
                                 "storage": "/shared/users/example/logs/DexGen/trainctl",
                                 "python": sys.executable, "gpu_model": "RTX 5090"}},
        })
        self.assertEqual(trainctl.project(shared_projects)["id"], "dexgen-mujoco")
        self.assertEqual(trainctl.project(shared_repo)["id"], "dexgen-mujoco")
        with patch.object(worker, "SHARED_PLANS", self.root / "shared_plans"):
            ident = self.spec["id"]
            worker.mirror_plan({"id": ident, "record": {"spec": self.spec, "submitted": True}})
            worker.mirror_plan({"id": ident, "record": {"spec": self.spec, "submitted": False}})
            listed = worker.list_shared_plans({})
            self.assertTrue(listed[ident]["submitted"])


if __name__ == "__main__":
    unittest.main()
