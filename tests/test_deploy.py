"""Install and exercise a clean copy without a network or real user state."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Deployment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.env = {"HOME": str(self.home), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
        self.settings = self.home / "settings.json"
        self.config = json.loads((ROOT / "examples/settings.json").read_text())
        self.config.update(primary="newuser", profiles=["dexgen-mujoco", "dexflex", "command"],
                           mail=dict(transport="thunderbird", sender="me@example.org", recipient="to@example.org"))
        self.config["hosts"]["pro6000"]["ssh"] = "my-alt"
        self.update()
        for project in ("DexGenProjects/DexGenReproduction_MuJoCo-YanDeveloping", "DexFlexProjects/DexFlex", "MyProject"):
            (self.home / "PhdResearch" / project).mkdir(parents=True)

    def update(self):
        self.settings.write_text(json.dumps(self.config))

    def deploy(self, *args, success=True):
        result = subprocess.run([sys.executable, str(ROOT / "setup.py"), "--settings", str(self.settings), *args],
                                env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)

    def test_install_enable_and_upgrade(self):
        self.deploy("doctor")
        self.deploy("install")
        self.deploy("install")
        self.assertTrue((self.home / ".config/systemd/user/trainctl-view.service").is_file())
        executable = self.home / ".local/bin/trainctl"
        for project in ("DexGenProjects", "DexFlexProjects", "MyProject"):
            def call(*args):
                return json.loads(subprocess.check_output([str(executable), *args], env=self.env,
                                  cwd=self.home / "PhdResearch" / project))
            self.assertFalse(call("project")["enabled"])
            profile = call("enable")
            self.assertEqual(call("project"), profile)
            self.assertEqual(profile["hosts"]["pro6000"]["ssh"], "my-alt")
            self.assertTrue(profile["hosts"]["5090x4"]["repo"].startswith("/shared/users/newuser/"))
            self.assertEqual(call("list"), [])
            self.assertTrue(Path(call("view")["path"]).is_file())
        manifest = self.home / ".mozilla/native-messaging-hosts/org.trainctl.mail.json"
        self.assertTrue(os.access(json.loads(manifest.read_text())["path"], os.X_OK))
        self.assertTrue(call("mail", "status")["enabled"])
        conf = self.home / ".config/trainctl/config.json"
        conf.write_text("{}")
        self.deploy("install", success=False)
        self.assertEqual(conf.read_text(), "{}")
        self.deploy("install", "--upgrade")
        self.assertTrue(list(self.home.glob(".local/share/trainctl/backups/*/.config/trainctl/config.json")))

    def test_no_placeholder_account(self):
        self.config["primary"] = "CHANGE_ME"
        self.update()
        self.deploy("install", success=False)
        self.assertFalse((self.home / ".local/bin/trainctl").exists())

    def test_no_cross_account_path(self):
        self.config["hosts"]["5090x4"]["env"] = "/shared/users/other/envs/app"
        self.update()
        self.deploy("install", success=False)

    def test_shared_profiles(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("trainctl_setup", ROOT / "setup.py")
        deploy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(deploy)
        site, config = deploy.configuration(self.config, True)
        self.assertEqual(site["role"], "shared")
        files = deploy.files_for_install(self.config, site, config, True)
        self.assertTrue(all(str(p).startswith("/shared/users/newuser/") for p in files))
        self.assertFalse(any("gmail" in str(p) for p in files))
        self.assertTrue(all(p.startswith("/shared/users/newuser/projects/") for p in config["profiles"]))


if __name__ == "__main__":
    unittest.main()
