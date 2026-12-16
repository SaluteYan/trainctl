"""Run-intake, lifecycle recording, and artifact access on one training host."""

import fcntl
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from tempfile import NamedTemporaryFile


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            shared_meta = in_shared(path) and any(
                part in path.parts for part in (".local", ".config")
            )
            if shared_meta:
                os.fchmod(handle.fileno(), 0o660)
            elif path.name in {"start.json", "end.json", "submitted.json"} and (
                os.environ.get("SLURM_JOB_ID") or in_shared(path)
            ):
                # NamedTemporaryFile masks inherited MPS/multi-UID owner ACLs by default.
                os.fchmod(handle.fileno(), 0o640)
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


LAB_SLURM_PATH = "/opt/lab-slurm/wrappers:/opt/lab-slurm/25.11.9/bin:/opt/lab-slurm/bin"
# SSH invokes this module with python -c. Only the non-secret site settings
# travel with the worker, including when Slurm runs a staged copy.
if "TRAINCTL_SITE" not in globals():
    TRAINCTL_SITE = read_json(Path(__file__).with_name("site.json")) or {}
SHARED = Path(TRAINCTL_SITE.get("shared", "/shared/users/UNCONFIGURED"))
CLUSTER_STATUS_URLS = tuple(TRAINCTL_SITE.get("status_urls", []))
SHARED_PLANS = SHARED / ".local/share/trainctl/plans"


def in_shared(path):
    return any(parent == Path(path) or parent in Path(path).parents
               for parent in (SHARED, SHARED.resolve()))


def git_prefix(repo):
    """Map an already trusted shared checkout to its canonical mount alias."""
    prefix = ["git"]
    if not repo or not in_shared(repo):
        return prefix
    resolved = Path(repo).resolve()
    try:
        relative = resolved.relative_to(SHARED.resolve())
    except ValueError:
        return prefix
    logical = SHARED / relative
    trusted = subprocess.run(["git", "config", "--global", "--get-all", "safe.directory"],
                             text=True, capture_output=True, cwd="/")
    if str(logical) in trusted.stdout.splitlines() and logical.resolve() == resolved:
        prefix.extend(["-c", f"safe.directory={resolved}"])
    return prefix


def command(*args, cwd=None):
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    if Path("/opt/lab-slurm/bin").is_dir() and "/opt/lab-slurm/bin" not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{env.get('PATH', '/usr/bin:/bin')}:{LAB_SLURM_PATH}"
    if args[0] == "git":
        args = [*git_prefix(cwd), *args[1:]]
    return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.PIPE, env=env).strip()


def fetch_status_api(primary=None, timeout=4):
    from urllib.request import ProxyHandler, build_opener

    urls = [u for u in (primary, *CLUSTER_STATUS_URLS) if u]
    last_exc = None
    for url in dict.fromkeys(urls):
        try:
            with build_opener(ProxyHandler({})).open(url, timeout=timeout) as resp:
                return json.load(resp)
        except OSError as exc:
            last_exc = exc
    raise last_exc or ValueError("集群状态接口不可达")


def run_path(spec):
    if not re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{12}", spec["id"]):
        raise ValueError("Invalid run ID")
    root = Path(spec["storage"]) / spec["id"]
    return root / "job" if spec.get("slurm") else root


def gpu_inventory():
    report = command("nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu",
                     "--format=csv,noheader,nounits")
    result = {}
    for line in report.splitlines():
        index, uuid, free, load = (item.strip() for item in line.split(","))
        if free.isdigit() and load.isdigit():
            result[uuid] = {"index": int(index), "free_mib": int(free), "load": int(load)}
    return result


def repo_identity(repo):
    """Normalize HTTPS, SSH and GitHub SSH aliases without recording credentials."""
    from urllib.parse import urlsplit
    try:
        url = command("git", "remote", "get-url", "origin", cwd=repo)
    except subprocess.CalledProcessError:
        return ""
    if "://" not in url:
        match = re.fullmatch(r"(?:[^@/:]+@)?([^/:]+):(.+)", url)
        if not match:
            return ""
        url = "ssh://" + match[1] + "/" + match[2]
    parsed = urlsplit(url)
    host = parsed.hostname
    if not host or not re.fullmatch(r"[\w.-]+", host) or host.startswith("-"):
        return ""
    if parsed.scheme == "ssh" and host != "github.com":
        response = subprocess.run(["ssh", "-G", host], capture_output=True, text=True)
        host = next((line.split()[1] for line in response.stdout.splitlines()
                     if line.startswith("hostname ")), host)
    path = re.sub(r"\.git$", "", parsed.path.strip("/"))
    return f"{host}/{path}".lower() if path else ""


def branch_checkout(repo, branch, expected, create):
    refs = command("git", "worktree", "list", "--porcelain", cwd=repo)
    for section in refs.split("\n\n"):
        lines = section.splitlines()
        if "branch refs/heads/" + branch in lines:
            tree = Path(lines[0][9:])
            if tree.parent.resolve() != repo.parent.resolve() or not tree.is_dir():
                raise ValueError("该分支未在对应共享项目目录检出，请核对工作树")
            return repo.parent / tree.name
    if not create:
        raise ValueError("共享端尚未检出该分支。只读预检不会创建工作树，请先同步对应版本")
    command("git", "check-ref-format", "--branch", branch, cwd=repo)
    remote = "refs/heads/" + branch
    result = command("git", "ls-remote", "--heads", "origin", remote, cwd=repo)
    if not result or result.split()[0] != expected:
        raise ValueError("共享端缺少同版本分支，请先将已提交版本推送到 origin")
    command("git", "fetch", "--no-tags", "origin", remote, cwd=repo)
    if command("git", "rev-parse", "FETCH_HEAD", cwd=repo) != expected:
        raise ValueError("获取期间分支已更新，请重新规划")
    repo_name = repo_identity(repo).split("/")[-1]
    prefix = repo.name[:len(repo_name)] if repo_name and repo.name.lower().startswith(repo_name) else repo.name
    target = repo.parent / (prefix + "-" + branch.replace("/", "-"))
    if target.exists():
        raise ValueError("目标工作树目录已存在，请核对归属")
    exists = subprocess.run(["git", *git_prefix(repo)[1:], "show-ref", "--verify", "--quiet", remote], cwd=repo)
    if exists.returncode == 0:
        if command("git", "rev-parse", remote, cwd=repo) != expected:
            raise ValueError("共享端同名分支已有不同提交")
        command("git", "worktree", "add", str(target), branch, cwd=repo)
    else:
        command("git", "worktree", "add", "-b", branch, str(target), expected, cwd=repo)
    return target


def shared_source(payload):
    repo = Path(payload["repo"])
    ref = payload["commit"]
    identity = repo_identity(repo)
    if payload.get("repository") and payload["repository"] != identity:
        raise ValueError("本机与共享仓库的 origin 不一致")
    if payload.get("discover") and not identity:
        raise ValueError("请先为共享工作树配置 origin")
    if payload.get("discover"):
        repo = branch_checkout(repo, payload["branch"], payload["local_commit"], payload.get("create", False))
    if not repo.is_absolute() or not re.fullmatch(r"[A-Za-z0-9_./][A-Za-z0-9_.~^/-]*",ref):
        raise ValueError("无效共享仓库或 Git 版本")
    commit = command("git","rev-parse","--verify",ref+"^{commit}",cwd=repo)
    if commit != command("git","rev-parse","HEAD",cwd=repo):
        raise ValueError("指定提交与当前共享工作树不同，请核对版本")
    if payload.get("branch") and command("git","branch","--show-current",cwd=repo)!=payload["branch"]:
        raise ValueError("共享工作树当前分支与配置不同")
    if payload.get("adapter") == "dexflex_v4":
        paths = ("experiments/l20_contact_v4/train_all.py", "experiments/l20_contact_v4/protocol.py")
    elif payload.get("adapter") == "command":
        paths = ()
    else:
        paths = ("scripts/train_mujoco_ppo.py", "dexgen/rl/ppo.py")
        if command("git","ls-tree","--name-only",commit,"--","dexgen/poise/ppo.py",cwd=repo):
            paths += ("dexgen/poise/ppo.py",)
    if payload.get("local_commit") and payload["local_commit"] != commit:
        raise ValueError("共享工作树与本机提交不一致，请先同步，禁止回退默认分支")
    branch = command("git", "branch", "--show-current", cwd=repo)
    return {"commit": commit, "branch": branch, "repository": identity, "repo": str(repo), "files": {p: command("git", "show", commit + ":" + p, cwd=repo) for p in paths}}


def preflight(spec, check_gpu=True):
    repo = Path(spec["repo"])
    if spec.get("branch") and command("git", "branch", "--show-current", cwd=repo) != spec["branch"]:
        raise ValueError("工作树分支已变化，请重新规划")
    if spec.get("repository") and repo_identity(repo) != spec["repository"]:
        raise ValueError("仓库来源已变化，请重新规划")
    if command("git", "rev-parse", "HEAD", cwd=repo) != spec["commit"]:
        raise ValueError("Remote Git HEAD differs from the planned commit")
    if command("git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)AGENTS.md", cwd=repo):
        raise ValueError("Remote tracked files have local changes")
    if spec.get("adapter") == "mujoco_ppo" and command(
        "git", "ls-files", "--others", "--exclude-standard",
        "--", "scripts", "dexgen", "assets", "configs", "data", cwd=repo
    ):
        raise ValueError("Remote training directories contain untracked inputs or code")
    if spec.get("adapter")=="dexflex_v4":
        if command("git","ls-files","--others","--exclude-standard","--","experiments","dexflex",cwd=repo):
            raise ValueError("DexFlex 训练目录有未跟踪的文件")
        frozen = Path(spec["inputs"][1])
        command("sha256sum","--quiet","-c",frozen.name,cwd=frozen.parent)
    executable = Path(spec["argv"][0])
    if not executable.is_absolute() or not os.access(executable, os.X_OK):
        raise ValueError(f"Python or training executable unavailable: {executable}")
    for item in spec["inputs"]:
        path = repo / item
        if not path.exists():
            raise ValueError(f"Training input missing: {path}")
    storage = Path(spec["storage"])
    parent = next(path for path in (storage, *storage.parents) if path.is_dir())
    if not os.access(parent, os.W_OK) or shutil.disk_usage(parent).free < spec["disk_gib"] * 2**30:
        raise ValueError(f"Training storage unavailable: {storage}")
    if spec.get("slurm"):
        for item in spec["inputs"]:
            path = Path(item)
            if (repo / path).is_dir() and (path.is_absolute() or ".." in path.parts):
                raise ValueError("资产目录请使用仓库内相对路径")
        return slurm_check(spec)
    if not check_gpu:
        return {"code": spec["commit"]}
    inventory = gpu_inventory()
    for gpu in spec["gpus"]:
        actual = inventory.get(gpu["uuid"])
        if (not actual or actual["index"] != gpu["index"] or actual["free_mib"] < spec["min_free_mib"]
                or actual["load"] > spec["max_load"]):
            raise ValueError(f"GPU {gpu['index']} no longer meets the confirmed plan")
    return {gpu["uuid"]: inventory[gpu["uuid"]] for gpu in spec["gpus"]}


def job_name(spec):
    return "tc-" + spec["id"].split("-")[-1]


def slurm_args(spec, preview=False):
    r = spec["slurm"]
    directory = run_path(spec)
    mem_val = r.get("mem_gib", "auto")
    mem_arg = "auto" if mem_val in (None, "auto") else f"{mem_val}G"
    use_out_dir = r.get("out_dir", str(directory).startswith("/shared/users/"))
    files = []
    for item in dict.fromkeys(spec.get("inputs", [])):
        path = Path(spec["repo"]) / item
        if path.is_file():
            files.extend(["--input-file", str(path)])
    return ["lab-submit", *(["--dry-run"] if preview else []), *([] if r["node"] == "auto" else ["-w", r["node"]]),
            "-J", job_name(spec), "--vram", str(r["vram_gib"]), "--type", r["type"],
            "--compute", r["compute"], "--cpus", str(r["cpus"]), "--mem", mem_arg,
            *(["--strict-mem"] if r.get("strict_mem") else []),
            *(["--exclusive-gpu"] if r.get("exclusive_gpu") else []),
            *(["--extra-dirs", r["extra_dirs"]] if r.get("extra_dirs") else []),
            *(["--out-dir", str(directory / "training")] if use_out_dir else []),
            *files, "--time", r["time"], "-o", str(directory / "slurm.log"), "--",
            *(spec["argv"] if preview else ["/usr/bin/python3", str(directory / "_worker.py"), "execute", str(directory / "_request.json")])]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def slurm_check(spec):
    import shlex
    node = spec["slurm"]["node"]
    auto = node == "auto"
    if auto:
        states = command("sinfo", "-h", "-N", "-o", "%N|%T|%E").splitlines()
        by_node = {line.split("|")[0]:line.split("|",2)[1:] for line in states if line.count("|")>=2}
        state, reason = "auto", "dispatch-time selection"
    else:
        states = command("sinfo", "-h", "-N", "-n", node, "-o", "%N|%T|%E").splitlines()
        if not states or not all(row.startswith(node + "|") for row in states):
            raise ValueError(f"Slurm 节点不可用 {node}")
        _, state, reason = states[0].split("|", 2)
    output = command(*slurm_args(spec, True), cwd=spec["repo"])
    route = re.search(r"\| gres=(\S+) .*?shared_MPS=(ON|OFF)", output)
    if not route or "DRY-RUN" not in output:
        raise ValueError("无法核实 lab-submit 预览")
    gres, mps = route.groups()
    line = next(x for x in output.splitlines() if x.startswith("[lab-submit] DRY-RUN"))
    if "(broker)" in line:
        targets = json.loads(line.split(": ", 1)[1])["nodes"]
    else:
        options = shlex.split(line.split(": ", 1)[1])
        targets = [options[options.index("-w") + 1]] if "-w" in options else []
    if auto:
        allowed = spec["slurm"]["eligible"]
        if not targets or not set(targets) <= (set(allowed) & set(by_node)):
            raise ValueError("检测到空路由或未登记节点，拒绝提交")
        for candidate in targets:
            if not os.access(allowed[candidate]["python"], os.X_OK):
                raise ValueError(f"{candidate} 的共享解释器不可访问")
        if not any(re.fullmatch(r"(idle|mixed|allocated|mix|alloc)[+-]?",by_node[k][0].lower()) for k in targets):
            raise ValueError("没有可排队的节点")
    elif targets != [node]:
        raise ValueError("lab-submit 路由与方案节点不符")
    info = {"gres": gres, "mps": mps == "ON", "node_state": state, "reason": reason,
            "routing": next((s.split("Reason: ", 1)[1] for s in output.splitlines() if "Reason: " in s), "")}
    if spec["slurm"].get("type", "C") == "C" and not spec["slurm"].get("exclusive_gpu") and mps != "ON":
        info["mps_warning"] = "无渲染任务 shared_MPS=OFF（可能触发整卡分配或节点策略限制），提交前请核对原因"
    if auto:
        info.update(targets=sorted(set(targets)), states={n:by_node[n] for n in targets})
        if "allocation" in spec and spec["allocation"].get("targets") != info["targets"]:
            raise ValueError("Slurm 候选节点发生变化，请重新 plan 并确认")
    info["input_sha256"] = {i: sha256(Path(spec["repo"]) / i) for i in dict.fromkeys(spec["inputs"])
                            if (Path(spec["repo"]) / i).is_file()}
    if spec.get("adapter")=="dexflex_v4" and info["input_sha256"][spec["inputs"][0]]!=spec["parameters"]["expert_sha256"]:
        raise ValueError("DexFlex 专家数据与提交的训练协议不匹配")
    if "allocation" in spec and info["input_sha256"] != spec["allocation"].get("input_sha256"):
        raise ValueError("训练输入内容变化，请重新 plan 并确认")
    if "allocation" in spec and any(spec["allocation"][k] != info[k] for k in ("gres", "mps")):
        raise ValueError("Slurm 分片或 MPS 分配变化，请重新 plan 并确认")
    if not auto and not re.fullmatch(r"(idle|mixed|allocated|mix|alloc)[+-]?", state.lower()):
        raise ValueError(f"{node} {state} {reason}，本次不提交，恢复调度后重新预检。预览 {gres}, MPS {mps}")
    return info


def shared_storage(spec):
    # Shared project roots inherit default ACLs on the storage host.
    # NFS clients cannot set per-user POSIX ACLs, so preserve the inherited ACL mask.
    return in_shared(spec["storage"])


def prepare_job(spec, runner):
    # Only a fresh run workspace goes through the cluster's automatic MPS ACLs.
    directory = run_path(spec)
    old_umask = os.umask(0) if shared_storage(spec) else None
    try:
        directory.mkdir(mode=0o770 if shared_storage(spec) else 0o700)
    finally:
        if old_umask is not None:
            os.umask(old_umask)
    code = directory / "_code"
    code.mkdir()
    with subprocess.Popen([*git_prefix(spec["repo"]), "archive", spec["commit"]], cwd=spec["repo"], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "-xf", "-", "-C", str(code)], stdin=git.stdout, check=True)
        if git.wait():
            raise ValueError("Git 快照导出失败")
    replacements = {}
    for item in dict.fromkeys(spec["inputs"]):
        if spec.get("adapter")=="dexflex_v4":
            # Read-only, pinned expert dataset and frozen asset manifest.
            continue
        source = Path(spec["repo"]) / item
        if Path(item).is_absolute() or ".." in Path(item).parts or not (code / item).exists():
            if not source.is_file():
                raise ValueError(f"资产目录必须使用仓库内的相对路径 {source}")
            dest = directory / "_inputs" / str(len(replacements)) / source.name
            dest.parent.mkdir(parents=True)
            shutil.copyfile(source, dest)
            replacements[item] = str(dest)
    for item, expected in spec["allocation"]["input_sha256"].items():
        if sha256(code / replacements.get(item, item)) != expected:
            raise ValueError("快照输入与方案不一致")
    argv = []
    for token in spec["argv"]:
        key, eq, val = token.partition("=")
        argv.append(key + eq + replacements.get(val, val) if eq else replacements.get(token, token))
    staged = dict(spec, repo=str(code), argv=argv, inputs=[replacements.get(i, i) for i in spec["inputs"]])
    staged["staged_hashes"] = {replacements.get(k, k): v for k, v in spec["allocation"]["input_sha256"].items()}
    (directory / "_worker.py").write_text(runner, encoding="utf-8")
    write_json(directory / "_request.json", staged)
    if shared_storage(spec):
        (directory / "_request.json").chmod(0o640)
        (directory / "_worker.py").chmod(0o640)
    return staged


def submit_slurm(spec, runner):
    directory = run_path(spec)
    control = directory.parent
    old_umask = os.umask(0) if shared_storage(spec) else None
    try:
        control.mkdir(mode=0o770 if shared_storage(spec) else 0o700, parents=True, exist_ok=True)
    finally:
        if old_umask is not None:
            os.umask(old_umask)
    with (control / ".submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = control / "submitted.json"
        if receipt.exists():
            return {"id": spec["id"], "existing": True, **read_json(receipt)}
        try:
            checked = preflight(spec)
            staged = prepare_job(spec, runner)
            submission = slurm_args(staged)
            if shared_storage(spec):
                # Re-check the actual wrapper and staged files with the cluster
                # before recording any dispatch intent.
                output = command("lab-submit", "--dry-run", *submission[1:], cwd=directory)
                if "DRY-RUN" not in output or f"gres={checked['gres']} " not in output:
                    raise ValueError("快照的分配结果已变化，请重新预检")
                expected_mps = "ON" if checked["mps"] else "OFF"
                if f"shared_MPS={expected_mps}" not in output:
                    raise ValueError("快照的 MPS 模式已变化，请重新预检")
                if checked["mps"]:
                    command("lab-submit", "--preflight-only", *submission[1:], cwd=directory)
            if datetime.now(timezone.utc) > datetime.fromisoformat(spec["created_at"]) + timedelta(minutes=30):
                raise ValueError("方案已过期，请重新确认")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return {"declined": getattr(exc, "stderr", None) or str(exc)}
        data = {"submitted_at": now(), "job_name": job_name(spec)}
        # Persist intent before dispatch. A dropped SSH reply must never resubmit.
        write_json(receipt, data)
        result = subprocess.run(submission, cwd=directory, text=True, capture_output=True)
        output = result.stdout + "\n" + result.stderr
        match = re.search(r"(?im)^\s*Submitted batch job (\d+)\s*$", output)
        if match:
            data["job_id"] = match[1]
        else:
            data["submission_note"] = output.strip()[-900:] or "未收到 JobID，按唯一作业名核对"
            if result.returncode:
                data["submission_error"] = result.returncode
        write_json(receipt, data)
        return {"id": spec["id"], "existing": False, **data}


def slurm_state(spec, receipt):
    name = job_name(spec)
    jid = receipt.get("job_id")
    rows = command("squeue", "-h", "-n", name, "-o", "%i|%T|%N|%j|%R").splitlines()
    matches = [row.split("|", 4) for row in rows if row.count("|") >= 4 and row.split("|")[3] == name]
    if not matches:
        start = datetime.fromisoformat(receipt["submitted_at"]).astimezone().strftime("%Y-%m-%d")
        opts = ["-j", jid] if jid else ["-S", start, "--name=" + name]
        rows = command("sacct", "-aX", "-n", "-P", *opts, "-o", "JobID,State%40,NodeList,JobName%100,ExitCode").splitlines()
        matches = [row.split("|", 4) for row in rows if row.count("|") >= 4 and row.split("|")[3] == name]
    if not matches:
        return {}
    if len(matches) != 1 or (jid and matches[0][0] != jid) or not matches[0][0].isdigit():
        raise ValueError("Slurm JobID 与训练编号不唯一或不匹配")
    ident, state, nodes, _, detail = matches[0]
    return {"job_id": ident, "slurm_state": state.split()[0].rstrip("+"), "assigned_node": nodes,
            "slurm_detail": detail}


def collect_slurm(spec):
    directory = run_path(spec)
    receipt_path = directory.parent / "submitted.json"
    receipt = read_json(receipt_path)
    if not receipt:
        return {}
    start = read_json(directory / "start.json")
    end = read_json(directory / "end.json")
    state = slurm_state(spec, receipt)
    if start and start.get("job_id") and (receipt.get("job_id") or state.get("job_id")) not in (None, start["job_id"]):
        raise ValueError("启动记录中的 JobID 与提交回执不符")
    if not receipt.get("job_id") and state:
        receipt["job_id"] = state["job_id"]
        write_json(receipt_path, receipt)
    current = state.get("slurm_state", "UNKNOWN")
    if end and current in {"RUNNING", "COMPLETING", "CONFIGURING"}:
        # Wait for accounting to catch up before archiving a terminal status.
        end = None
    if not end and current in {"CANCELLED", "PREEMPTED", "TIMEOUT", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
                              "COMPLETED", "BOOT_FAIL", "DEADLINE", "REVOKED", "SPECIAL_EXIT"}:
        end = read_json(directory / "end.json")
        if not end:
            interrupted = current in {"CANCELLED", "TIMEOUT", "PREEMPTED", "COMPLETED"}
            end = end_record(spec, None, f"Slurm {current}，未收到训练结束记录，检查 slurm.log", lost=interrupted)
    if not end and not state and receipt.get("submission_error") and not start:
        # A broker transport failure can be ambiguous. Never retry automatically.
        current = "SUBMISSION_UNCONFIRMED"
    status = "running" if start else "queued" if state or receipt.get("job_id") else "unconfirmed"
    if current == "UNKNOWN" and not end:
        status = "unconfirmed"
    info = {**receipt, "slurm_state": current, **state, "status": status}
    if end and not state and not info.get("job_id") and start:
        info["job_id"] = start.get("job_id")
    if spec.get("submit_host"):
        assigned_node = (start or {}).get("assigned_node") or state.get("assigned_node")
        target = spec["slurm"]["eligible"].get(assigned_node)
        info["host"] = target["alias"] if target else "auto"
        if target:
            info["gpus"] = [{"host":target["alias"],"model":target["model"],"index":"Slurm 分配"}]
    if start and start.get("gpu_uuid"):
        try:
            if spec.get("submit_host") and info["host"] != spec["submit_host"]:
                cards = fetch_status_api(timeout=4)["nodes"].get(start["assigned_node"], {}).get("gpus", [])
                actual = next((g for g in cards if g["uuid"] == start["gpu_uuid"]), None)
            else:
                actual = gpu_inventory().get(start["gpu_uuid"])
        except (OSError, ValueError, subprocess.SubprocessError):
            actual = None
        if actual:
            info["gpus"] = [dict(info.get("gpus",spec["gpus"])[0], index=actual["index"], uuid=start["gpu_uuid"])]
    if not end and start:
        info["completed_rounds"], _, info["metrics"] = metrics(directory)
    return {"start": start, "end": end, "scheduler": info}


def cancel_slurm(spec, expected):
    receipt = read_json(run_path(spec).parent / "submitted.json")
    if not receipt or receipt.get("job_id") != expected or not re.fullmatch(r"[0-9]+", expected):
        raise ValueError("确认值必须与远端已登记的 Slurm JobID 相同")
    state = slurm_state(spec, receipt)
    if state.get("slurm_state") not in {"PENDING", "RUNNING", "CONFIGURING", "SUSPENDED"}:
        raise ValueError("作业不在可取消状态")
    return {"job_id": expected, "result": command("lab-cancel", expected)}


def unit_name(spec):
    return f"trainctl-{spec['id']}.service"


def systemd_state(spec):
    result = subprocess.run(["systemctl", "--user", "show", unit_name(spec),
                             "--property=ActiveState", "--value"], capture_output=True, text=True)
    if not result.stdout.strip():
        raise RuntimeError(result.stderr.strip() or "User systemd returned no state")
    return result.stdout.strip()


def launch(spec, runner):
    if spec.get("slurm"):
        return submit_slurm(spec, runner)
    directory = run_path(spec)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / ".submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if any((directory / name).exists() for name in ("submitted.json", "start.json", "end.json")):
            return {"id": spec["id"], "existing": True}
        if systemd_state(spec) in {"active", "activating", "reloading", "deactivating"}:
            return {"id": spec["id"], "existing": True}
        try:
            preflight(spec)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return {"declined": getattr(exc, "stderr", None) or str(exc)}
        request = directory / "request.json"
        write_json(request, spec)
        worker = directory / "_worker.py"
        worker.write_text(runner, encoding="utf-8")
        command("systemd-run", "--user", f"--unit={unit_name(spec)}",
                "--property=Type=exec", "--property=KillMode=mixed", "--",
                sys.executable, str(worker), "execute", str(request))
        write_json(directory / "submitted.json", {"submitted_at": now()})
    return {"id": spec["id"], "existing": False}


def allowed_run_roots(directory):
    roots = {directory.resolve()}
    training = directory / "training"
    if os.path.lexists(training):
        roots.add(training.resolve())
    return roots


def within_roots(resolved, roots):
    return any(resolved == root or root in resolved.parents for root in roots)


def walk_run_files(directory):
    if not directory.is_dir():
        return
    roots = allowed_run_roots(directory)
    for dirpath, dirnames, filenames in os.walk(directory, followlinks=True):
        current = Path(dirpath)
        rel_dir = current.relative_to(directory)
        dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "_")))
        if any(part.startswith((".", "_")) for part in rel_dir.parts):
            continue
        for filename in sorted(filenames):
            if filename.startswith((".", "_")):
                continue
            path = current / filename
            if path.is_symlink() or not path.is_file():
                continue
            if not within_roots(path.resolve(), roots):
                continue
            yield path


def artifacts(directory):
    result = []
    for path in walk_run_files(directory):
        relative = path.relative_to(directory)
        suffix = path.suffix.lower()
        name = path.name.lower()
        if name in {"start.json", "end.json", "request.json", "submitted.json"}:
            continue
        light = suffix in {".png", ".svg"} or name in {
            "configuration.json", "config.json", "metrics.jsonl", "completed.json",
            "training_metrics.json", "physics_failure.json", "smoke.json",
        } or name.startswith("eval") and suffix in {".json", ".csv"}
        if not light and not (suffix in {".pt", ".pth", ".ckpt", ".mp4", ".mov", ".webm", ".npz", ".h5"}
                              or name.endswith(".log") or name.startswith("events.out.tfevents")):
            continue
        size = path.stat().st_size
        result.append({"path": relative.as_posix(), "bytes": size, "light": light and size <= 32 * 2**20,
                       "media": (mimetypes.guess_type(str(path))[0] or "").startswith("video/")})
    return sorted(result, key=lambda item: item["path"])


def metrics(directory):
    first = {}
    last = {}
    for path in (directory / "metrics.jsonl", directory / "training" / "metrics.jsonl"):
        if path.is_file():
            with path.open(encoding="utf-8") as logs:
                for line in logs:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict):
                        if not first:
                            first = row
                        last = row
            break
    round_index = last.get("iter")
    keys = ("ep_goal_sr_pct", "ep_drop_pct", "pos_err_m", "rot_err_rad", "mean_step_rew", "fps")
    def selected(row):
        return {key: row[key] for key in keys
                if type(row.get(key)) in (int, float) and math.isfinite(row[key])}
    return (round_index + 1 if type(round_index) is int else None), selected(first), selected(last)


def reason_from_log(directory):
    for folder in (directory, directory / "training"):
        if (folder / "physics_failure.json").is_file():
            return "物理保护停止，详见 physics_failure.json"
    with (directory / "train.log").open("rb") as handle:
        handle.seek(max(0, handle.seek(0, os.SEEK_END) - 8192))
        lines = handle.read().decode("utf-8", errors="replace").splitlines()
    return next((line.strip()[:340] for line in reversed(lines) if line.strip()), "")


def end_record(spec, code, reason="", lost=False):
    directory = run_path(spec)
    completed_rounds, first, values = metrics(directory)
    start = read_json(directory / "start.json")
    state = "interrupted" if lost or code is not None and code < 0 else "completed" if code == 0 else "failed"
    record = {"id": spec["id"], "status": state, "exit_code": code, "actual_ended_at": None if lost else now(),
              "observed_at": now(), "completed_rounds": completed_rounds, "initial_metrics": first, "metrics": values,
              "reason": reason, "artifacts": artifacts(directory)}
    if start:
        record["actual_started_at"] = start["actual_started_at"]
    write_json(directory / "end.json", record)
    return record


def assigned_command(spec, node):
    args = list(spec["argv"])
    if spec["slurm"]["node"] == "auto":
        if node not in spec["allocation"]["targets"]:
            raise ValueError("实际节点未在用户确认范围内")
        target = spec["slurm"]["eligible"][node]
        args[0] = target["python"]
        return args, target
    if node != spec["slurm"]["node"]:
        raise ValueError("Slurm 分配节点与方案不一致")
    return args, {}


def execute(spec):
    directory = run_path(spec)
    locks = []
    child = None
    cancelled = None

    def stop(signum, _frame):
        nonlocal cancelled
        cancelled = signum
        if child is not None:
            child.send_signal(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        assigned = {}
        argv = spec["argv"]
        if spec.get("slurm"):
            jid = os.environ.get("SLURM_JOB_ID", "")
            node = os.environ.get("SLURMD_NODENAME") or os.environ.get("SLURM_JOB_NODELIST")
            if not jid.isdigit() or os.environ.get("SLURM_JOB_NAME") != job_name(spec):
                raise ValueError("未在指定 Slurm 作业内，拒绝执行")
            argv, target = assigned_command(spec,node)
            if not os.access(argv[0],os.X_OK):
                raise ValueError("实际节点的解释器不可用")
            if shared_storage(spec):
                cache = SHARED / ".cache"
                env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                           TORCH_HOME=str(cache/"torch"), HF_HUB_CACHE=str(cache/"huggingface/hub"),
                           WARP_CACHE_PATH=str(directory/"_cache/warp"),
                           TORCH_EXTENSIONS_DIR=str(directory/"_cache/torch"))
            for item, expected in spec.get("staged_hashes", {}).items():
                if sha256(Path(spec["repo"]) / item) != expected:
                    raise ValueError("排队期间训练输入发生变化")
            for path in spec["inputs"]:
                if not os.access(Path(spec["repo"]) / path, os.R_OK):
                    raise ValueError(f"训练输入不可读 {path}")
            if spec.get("adapter")=="dexflex_v4":
                manifest=Path(spec["inputs"][1])
                command("sha256sum","--quiet","-c",manifest.name,cwd=manifest.parent)
            env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            assigned = {"job_id": jid, "assigned_node": node, "slurm_job_gpus": env.get("SLURM_JOB_GPUS"),
                        "visible_devices": env.get("CUDA_VISIBLE_DEVICES")}
            if target:
                assigned.update(host=target["alias"], runtime_python=argv[0], runtime_gpu=target["model"])
            try:
                inventory = gpu_inventory()
                if len(inventory) == 1:
                    assigned["gpu_uuid"] = next(iter(inventory))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        else:
            lock_dir = Path.home() / ".local/state/trainctl/gpus"
            lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            for gpu in sorted(spec["gpus"], key=lambda gpu: gpu["uuid"]):
                if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", gpu["uuid"]):
                    raise ValueError("Invalid GPU UUID")
                lock = (lock_dir / gpu["uuid"]).open("a")
                locks.append(lock)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError(f"GPU {gpu['index']} already has a managed training process") from exc
            preflight(spec)
            env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu["uuid"] for gpu in spec["gpus"])
        if cancelled:
            end_record(spec, -cancelled, "启动前取消")
            return 128 + cancelled
        with (directory / "train.log").open("ab") as output:
            child = subprocess.Popen(argv, cwd=spec["repo"], stdout=output, stderr=subprocess.STDOUT,
                                     env=env)
            write_json(directory / "start.json", {"id": spec["id"], "actual_started_at": now(),
                                                  "pid": child.pid, "parameters": spec["parameters"], **assigned})
            if cancelled:
                child.send_signal(cancelled)
            code = child.wait()
        if shared_storage(spec) and spec.get("slurm"):
            # Atomic checkpoint writers create 0600 temporary files. Restore
            # read access for the submitting UID via its inherited named ACL.
            for path in walk_run_files(directory):
                if path.suffix == ".pt" and "training" in path.relative_to(directory).parts and path.stat().st_uid == os.geteuid():
                    path.chmod(0o640)
        end_record(spec, code, reason_from_log(directory) if code else "")
        return code if code >= 0 else 128 - code
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        end_record(spec, 1, str(exc))
        return 1
    finally:
        for lock in locks:
            lock.close()


def collect(spec):
    if spec.get("slurm"):
        return collect_slurm(spec)
    directory = run_path(spec)
    if not directory.is_dir():
        return {}
    start = read_json(directory / "start.json")
    end = read_json(directory / "end.json")
    submitted = read_json(directory / "submitted.json")
    if end is None and (start or submitted):
        state = systemd_state(spec)
        if state in {"inactive", "failed"}:
            end = read_json(directory / "end.json")
            if end is None:
                end = end_record(spec, None, "远端训练服务退出，未留下正常退出记录", lost=True)
    return {"start": start, "end": end}


VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv", ".avi"}


def video_location(path):
    """Permit a regular file in personal logs, including an equivalent Slurm pool route."""
    relative = path.relative_to(SHARED / "logs")
    if any(part.startswith(".") for part in relative.parts):
        raise ValueError("无效的视频路径")
    actual = path.resolve(strict=True)
    valid = {SHARED.resolve() / "logs" / relative}
    if len(actual.parts) > 4 and actual.parts[1] == "shared_pools":
        pool = Path("/shared_pools") / actual.parts[2] / "users"
        valid.update([pool / SHARED.name / "logs" / relative,
                      pool / ".access" / SHARED.name / "files" / "logs" / relative])
    if actual not in valid:
        raise ValueError("视频文件不在个人日志目录")
    return actual


def video_stat(path):
    actual = video_location(path)
    if path.suffix.lower() not in VIDEO_SUFFIXES or path.is_symlink() or not actual.is_file():
        raise ValueError("无效的视频文件")
    stat = actual.stat()
    if not stat.st_size:
        raise ValueError("视频是空文件")
    return stat


def export_video(item, output):
    path = Path(item["source"])
    stat = video_stat(path)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if (not os.path.samestat(stat, opened) or opened.st_size != item["bytes"]
                or opened.st_mtime_ns != item["mtime_ns"]):
            raise ValueError("视频版本已变化，请同步后重新选择")
        shutil.copyfileobj(stream, output)
        if os.fstat(stream.fileno()).st_mtime_ns != opened.st_mtime_ns:
            raise ValueError("传输时视频已更新，请重新同步")


def file_path(spec, name):
    directory = run_path(spec)
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Artifact is missing or outside the run directory")
    path = directory / rel
    if path.is_symlink() or not path.is_file() or not within_roots(path.resolve(), allowed_run_roots(directory)):
        raise ValueError("Artifact is missing or outside the run directory")
    return path


def mirror_plan(payload):
    ident = payload.get("id", "")
    record = payload.get("record")
    if not re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{12}", ident) or not isinstance(record, dict):
        raise ValueError("Invalid plan mirror payload")
    SHARED_PLANS.mkdir(mode=0o770, parents=True, exist_ok=True)
    target = SHARED_PLANS / f"{ident}.json"
    existing = read_json(target)
    if existing and existing.get("submitted") and not record.get("submitted"):
        return {"id": ident, "preserved": True}
    write_json(target, record)
    return {"id": ident, "mirrored": True}


def list_shared_plans(_payload):
    if not SHARED_PLANS.is_dir():
        return {}
    result = {}
    for path in sorted(SHARED_PLANS.glob("*.json")):
        if re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{12}", path.stem):
            value = read_json(path)
            if isinstance(value, dict) and isinstance(value.get("spec"), dict):
                result[path.stem] = value
    return result


def main():
    operation = sys.argv[1]
    if operation == "execute":
        return execute(read_json(Path(sys.argv[2])))
    payload = json.loads(sys.argv[2])
    if operation == "export_video":
        export_video(payload, sys.stdout.buffer)
        return 0
    if operation == "fetch":
        with file_path(payload["spec"], payload["name"]).open("rb") as source:
            shutil.copyfileobj(source, sys.stdout.buffer)
        return 0
    operations = {"source": shared_source, "preflight": preflight, "collect": collect,
                  "list_artifacts": lambda spec: artifacts(run_path(spec)),
                  "mirror_plan": mirror_plan, "list_shared_plans": list_shared_plans}
    if operation == "launch":
        value = launch(payload["spec"], payload["source"])
    elif operation == "cancel":
        value = cancel_slurm(payload["spec"], payload["job_id"])
    elif operation == "health":
        value = {"python": sys.version.split()[0], "systemd": command("systemctl", "--user", "is-active",
                                                                      "default.target"), "gpus": gpu_inventory()}
    else:
        value = operations[operation](payload)
    print(json.dumps(value, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        print(detail, file=sys.stderr)
        sys.exit(1)
