#!/usr/bin/env python3
"""Trainctl 中文部署向导。演示、诊断和安装均不申请 GPU。"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
HOME = Path.home()
EXAMPLES = HERE / "examples"
PROGRAMS = ("videos.py", "bridge.py", "dashboard.py", "journal.py", "trainctl.py", "worker.py", "mail_notify.py", "thunderbird_host.py", "view.py", "overview.html")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def ask(label, default=""):
    answer = input(f"{label} [{default}] " if default else f"{label} ").strip()
    return answer or default


def initialize(path):
    if path.exists():
        raise ValueError(f"{path} 已存在，请直接编辑")
    data = read(EXAMPLES / "settings.json")
    data["primary"] = ask("集群主账号（/shared/users/ 后面的名字）")
    data["slurm_account"] = ask("个人专属 Slurm 计费账号（可选，共用账号请留空）")
    data["projects"] = ask("本机科研目录", data["projects"])
    names = ask("选择模板，多个用逗号隔开（dexgen-mujoco、dexflex、command）", "dexgen-mujoco")
    data["profiles"] = [s.strip() for s in names.replace("，", ",").split(",")]
    url = ask("实验室集群首页网址", "http://lab-gpu.local").rstrip("/")
    data["status_urls"] = [url if url.endswith("/api/status") else url + "/api/status"]
    for h in data["hosts"].values():
        h["ssh"] = ask(f"{h['node']} 在你电脑上的 SSH 别名", h["ssh"])
    sender = ask("可选，Thunderbird 已登录的发件地址（直接回车跳过邮件）")
    if sender:
        data["mail"] = {"sender": sender, "recipient": ask("收件邮箱", sender), "transport": "thunderbird"}
    configuration(data, False)
    with path.open("xb") as out:
        os.fchmod(out.fileno(), 0o600)
        out.write(dump(data))
    print(f"已生成 {path}。请检查项目路径，下一步执行 python3 setup.py doctor")


def configuration(data, shared):
    user = data["primary"]
    if user == "CHANGE_ME" or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", user):
        raise ValueError("请填写集群主账号 primary")
    root = Path("/shared/users") / user
    local = Path(data["projects"]).expanduser()
    if not local.is_absolute():
        raise ValueError("projects 应为绝对路径或以 ~/ 开头")
    urls = data["status_urls"]
    if not urls or any(urlparse(url).scheme not in ("http", "https") or not urlparse(url).hostname
                       or urlparse(url).username for url in urls):
        raise ValueError("请提供有效的集群状态网址")
    nodes = data["hosts"]
    if not nodes or data["origin"] not in nodes:
        raise ValueError("origin 必须对应 hosts 中的提交入口")
    aliases = {}
    for key, host in nodes.items():
        alias = host["ssh"]
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", alias):
            raise ValueError(f"请在 ~/.ssh/config 定义 {key} 的 SSH 别名")
        aliases[key] = alias
    if len({n["node"] for n in nodes.values()}) != len(nodes):
        raise ValueError("Slurm 节点名称重复")
    site = {"role": "shared" if shared else "local", "shared": str(root),
            "origin_ssh": aliases[data["origin"]], "status_urls": urls}
    if data.get("slurm_account"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", data["slurm_account"]):
            raise ValueError("请核对个人 Slurm 计费账号")
        site["slurm_account"] = data["slurm_account"]
    if data.get("fallback"):
        backup = nodes[data["fallback"]]
        site.update(fallback_ssh=backup["ssh"], fallback_node=backup["node"])

    def expand(text):
        return (text.replace("{home}", str(HOME)).replace("{projects}", str(local))
                .replace("{shared}", str(root)))

    def shared_path(text):
        value = Path(expand(text))
        if root not in value.parents or ".." in value.parts:
            raise ValueError(f"请在 {root} 下设置路径，当前为 {value}")
        return str(value)

    profiles = {}
    for name in data["profiles"]:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            raise ValueError("无效模板名")
        template = data.get("overrides", {}).get(name)
        if template is None:
            template = read(EXAMPLES / (name + ".json"))
        profile = dict(template)
        ident = profile["id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", ident) or ident == "all":
            raise ValueError(f"无效项目编号 {ident}")
        repo = shared_path(profile.pop("repo"))
        storage = shared_path(profile.pop("storage"))
        if profile.get("scheduler") != "lab-slurm":
            raise ValueError("部署模板需要 scheduler=lab-slurm")
        if profile["adapter"] not in ("dexflex_v4", "mujoco_ppo", "command"):
            raise ValueError("未知项目适配器")
        if profile["adapter"] == "dexflex_v4" and len(profile.get("inputs", [])) != 2:
            raise ValueError("DexFlex 需要专家数据和冻结清单两个输入")
        if profile["adapter"] == "command" and "{log_dir}" not in profile.get("command", []):
            raise ValueError("训练命令必须包含独立的 {log_dir} 参数")
        if "command" in profile:
            profile["command"] = [expand(arg) for arg in profile["command"]]
        if "inputs" in profile:
            profile["inputs"] = [shared_path(p) if expand(p).startswith("/") else p for p in profile["inputs"]]
        if profile.get("worktrees"):
            profile["worktrees"] = {branch: {"local": expand(route["local"]) if not shared else shared_path(route["shared"]),
                                             "shared": shared_path(route["shared"])}
                                    for branch, route in profile["worktrees"].items()}
        remote_root = Path(repo).parent if Path(repo).parent.name.endswith("Projects") else Path(repo)
        profile.update(root=str(remote_root) if shared else expand(profile["root"]),
                       code_root=repo if shared else expand(profile["code_root"]),
                       shared_origin=data["origin"], cluster_status=urls[0], hosts={})
        if not all(Path(profile[key]).is_absolute() for key in ("root", "code_root")):
            raise ValueError("项目和工作树需要绝对路径")
        for key, node in nodes.items():
            env = profile.get("envs", {}).get(key, node["env"])
            executable = shared_path(str(root / "envs" / env / "bin/python"))
            profile["hosts"][key] = dict(ssh=node["ssh"], node=node["node"], gpu_model=node["gpu_model"],
                                         repo=repo, source_repo=repo, storage=storage, python=executable)
        if profile["root"] in profiles or any(item["id"] == ident for item in profiles.values()):
            raise ValueError("请为每个项目指定不同的项目目录和编号")
        profiles[profile["root"]] = profile
    if not profiles:
        raise ValueError("请至少选择一个项目模板")
    return site, {"hosts": aliases, "profiles": profiles, "grafana_query_url": data.get("grafana_query_url", "")}


def files_for_install(data, site, config, shared):
    prefix = Path(site["shared"]) if shared else HOME
    lib = prefix / ".local/lib/trainctl"
    cfg = prefix / ".config/trainctl"
    files = {}
    for name in PROGRAMS:
        contents = (HERE / "app" / name).read_bytes()
        if name.endswith(".py"):
            compile(contents, name, "exec")
        executable = name in ("trainctl.py", "thunderbird_host.py")
        files[lib / name] = contents, (0o750 if executable else 0o640)
    files[lib / "site.json"] = dump(site), 0o640
    files[cfg / "config.json"] = dump(config), (0o660 if shared else 0o600)
    if shared:
        return files
    for item in (HERE / "systemd").glob("trainctl-*.*"):
        files[HOME / ".config/systemd/user" / item.name] = item.read_bytes(), 0o644
    launcher = "trainctl-overview.desktop"
    desktop = (HERE / "assets" / launcher).read_text().replace("{home}", str(HOME))
    files[HOME / ".local/share/applications" / launcher] = desktop.encode(), 0o644
    if data.get("mail"):
        mail = dict(data["mail"])
        if mail.get("transport") != "thunderbird" or any(
            not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", mail[k]) for k in ("sender", "recipient")
        ):
            raise ValueError("请填写 Thunderbird 发件和收件地址")
        prior = cfg / "gmail-notifications.json"
        mail["notify_since"] = read(prior)["notify_since"] if prior.exists() else datetime.now(timezone.utc).isoformat()
        files[prior] = dump(mail), 0o600
        xpi = HERE / "assets/trainctl-mail.xpi"
        with ZipFile(xpi) as bundle:
            for name in ("manifest.json", "mail.js"):
                if bundle.read(name) != (HERE / "thunderbird-extension" / name).read_bytes():
                    raise ValueError("扩展包和源码不同，请重建 XPI")
        files[lib / xpi.name] = xpi.read_bytes(), 0o600
        manifest = "org.trainctl.mail.json"
        host = read(HERE / "assets" / manifest)
        host["path"] = str(lib / "thunderbird_host.py")
        files[HOME / ".mozilla/native-messaging-hosts" / manifest] = dump(host), 0o600
    return files


def install(args, data, site, config):
    shared = args.shared
    prefix = Path(site["shared"]) if shared else HOME
    if shared and (not prefix.is_dir() or not shutil.which("lab-submit")):
        raise ValueError("请在已挂载本人共享目录、能使用 lab-submit 的节点安装共享端")
    if shared and args.timer:
        raise ValueError("仅本机需要后台同步定时器")
    lib = prefix / ".local/lib/trainctl"
    entry = prefix / ("bin" if shared else ".local/bin") / "trainctl"
    if os.path.lexists(entry) and (not entry.is_symlink() or entry.resolve() != (lib / "trainctl.py").resolve()):
        raise ValueError(f"{entry} 已被其他程序占用")
    files = files_for_install(data, site, config, shared)
    for path, (content, _) in files.items():
        if path.is_symlink() or (path.exists() and path.read_bytes() != content and not args.upgrade):
            raise ValueError(f"已有不同文件 {path}，核对后使用 --upgrade 备份并更新")
    backup = prefix / ".local/share/trainctl/backups" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for path, (content, mode) in files.items():
        if path.is_file():
            if path.read_bytes() == content:
                continue
            saved = backup / path.relative_to(prefix)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, saved)
        path.parent.mkdir(mode=0o770 if shared else 0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(content)
            tmp = Path(out.name)
        tmp.chmod(mode)
        tmp.replace(path)
    entry.parent.mkdir(parents=True, exist_ok=True)
    if not entry.is_symlink():
        entry.symlink_to(lib / "trainctl.py")
    print("已安装", entry)
    if backup.exists():
        print("更新前的文件已备份到", backup)
    for root in config["profiles"]:
        print("确认要在此目录启用后执行", shlex.join([str(entry), "enable", "--project", root]))
    if args.timer:
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", "--now", "trainctl-sync.timer", "trainctl-view.service"], check=True)
        if args.upgrade:
            subprocess.run(["systemctl", "--user", "restart", "trainctl-view.service"], check=True)
    if data.get("mail") and not shared:
        print("请在 Thunderbird 中从文件安装", lib / "trainctl-mail.xpi")


def doctor(args, site, config):
    issues = []
    def check(name, ok):
        print("✓" if ok else "×", name)
        if not ok:
            issues.append(name)
    for program in ("git", "ssh", "tar", "python3"):
        check(program, shutil.which(program))
    for path, profile in config["profiles"].items():
        check(f"{profile['id']} 项目目录 {path}", Path(path).is_dir())
        check(f"代码目录 {profile['code_root']}", Path(profile["code_root"]).is_dir())
    if args.shared:
        for program in ("lab-submit", "lab-cancel", "squeue", "sacct"):
            check(program, shutil.which(program))
    if args.online:
        import urllib.request
        for url in site["status_urls"]:
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(url, timeout=6) as response:
                    nodes = json.load(response)["slurm_nodes"]
                break
            except (OSError, KeyError, ValueError):
                nodes = {}
        for profile in config["profiles"].values():
            for node in profile["hosts"].values():
                check("集群节点 " + node["node"], node["node"] in nodes)
                if args.shared:
                    continue
                source = (HERE / "app/worker.py").read_text(encoding="utf-8")
                helpers = source.split('if __name__ == "__main__":')[0]
                code = "TRAINCTL_SITE = " + repr(site) + "\n" + helpers + REMOTE_CHECK
                command = ["/usr/bin/python3", "-c", code, node["repo"], node["python"], node["storage"],
                           *profile.get("inputs", [])]
                result = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                                         "-o", "ConnectTimeout=6", node["ssh"], shlex.join(command)],
                                        timeout=40)
                check(f"{node['ssh']} 的共享代码、解释器、输入和存储", result.returncode == 0)
    if issues:
        raise ValueError(f"有 {len(issues)} 项待修复，请把上面的 × 行交给 AI 排查")
    print("检查通过。" if args.online else "本机检查通过。连接实验室网络后可用 doctor --online 检查集群。")


REMOTE_CHECK = """
import os, shutil, subprocess, sys
from pathlib import Path
repo, python, output, *inputs = sys.argv[1:]
for binary in ('lab-submit', 'lab-cancel', 'squeue', 'sacct', 'git', 'tar'):
    if not shutil.which(binary):
        sys.exit('缺少命令 ' + binary)
if not os.access(python, os.X_OK):
    sys.exit('解释器不可用 ' + python)
if not Path(output).is_dir() or not os.access(output, os.W_OK):
    sys.exit('请检查输出目录与跨节点权限 ' + output)
for item in inputs:
    if not os.access(Path(repo) / item, os.R_OK):
        sys.exit('输入不可读 ' + item)
sys.exit(subprocess.call([*git_prefix(repo),'-C',repo,'rev-parse','--short','HEAD']))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=HERE / "settings.json")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("init", help="创建本机私有配置")
    audit = sub.add_parser("doctor", help="检查配置和依赖")
    audit.add_argument("--online", action="store_true", help="逐台只读核对 SSH 和共享路径")
    deploy = sub.add_parser("install", help="安装个人版程序及配置")
    deploy.add_argument("--timer", action="store_true", help="开启本机用户级后台同步")
    deploy.add_argument("--upgrade", action="store_true", help="备份并更新已有不同文件")
    for option in (audit, deploy):
        option.add_argument("--shared", action="store_true", help="在共享节点运行")
    args = parser.parse_args()
    if args.action == "init":
        initialize(args.settings)
        return
    if not args.settings.is_file():
        raise ValueError("请先执行 python3 setup.py init 或复制 examples/settings.json 为 settings.json")
    if sys.version_info < (3, 8) or (not args.shared and sys.version_info < (3, 10)):
        raise ValueError("本机需要 Python 3.10+，共享节点需要 Python 3.8+")
    data = read(args.settings)
    site, config = configuration(data, args.shared)
    if args.action == "doctor":
        doctor(args, site, config)
    else:
        install(args, data, site, config)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        sys.exit(f"配置未完成：{exc}")
