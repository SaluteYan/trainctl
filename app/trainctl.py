#!/usr/bin/env python3
"""Project opt-in, confirmed launch, and local archive for remote training."""

import argparse
import ast
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

from worker import repo_identity, SHARED, TRAINCTL_SITE, in_shared, git_prefix, fetch_status_api, job_name, read_json, run_path, write_json


SOURCE = "TRAINCTL_SITE = " + repr(TRAINCTL_SITE) + "\n" + Path(__file__).resolve().with_name("worker.py").read_text(encoding="utf-8")
ON_CLUSTER = TRAINCTL_SITE.get("role") == "shared"
HOME_STATE = (Path.home() / ".local/share/trainctl").resolve()
DEFAULT_STATE = SHARED / ".local/share/trainctl" if ON_CLUSTER else HOME_STATE
DEFAULT_CONFIG = (SHARED if ON_CLUSTER else Path.home()) / ".config/trainctl/config.json"
STATE = Path(os.environ.get("TRAINCTL_STATE", DEFAULT_STATE)).expanduser().resolve()
CONFIG = Path(os.environ.get("TRAINCTL_CONFIG", DEFAULT_CONFIG)).expanduser()
ACTIVE = STATE / "projects"
PLANS = STATE / "plans"
KEYS = ("iterations", "num_envs", "minibatch_size", "mini_epochs", "horizon_length")
LABELS = {"ep_goal_sr_pct": "训练达标率 (%)", "ep_drop_pct": "掉落率 (%)", "pos_err_m": "位置误差 (m)",
          "rot_err_rad": "旋转误差 (rad)", "mean_step_rew": "每步奖励", "fps": "采样速度"}
RUN_ID = re.compile(r"\d{8}T\d{6}-[a-f0-9]{12}")
GUIDANCE = """## 训练追踪

进入本项目后用 trainctl project 确认项目，查资源用 trainctl cluster。正式训练先用 trainctl plan
展示候选节点、GPU、资源、MPS、提交版本、方案编号、有效期和关键参数。仅做预检时加
--no-confirmation-mail。用交互卡片或文字等待用户明确确认同一方案，收到确认后才可执行
trainctl start ID --confirm ID。过期或更改资源、参数、代码后重新确认。
使用 trainctl list --refresh 核对 JobID、状态和结果，状态不明时先核对回执和队列。
查看总览用 trainctl view，按需取回产物用 trainctl fetch。只有用户明确授权取消时才运行
trainctl cancel ID --confirm-job JOB_ID。该工具使用实验室的共享 Git 仓库和调度器。
生成方案时根据对话填写 --title 短标题、--situation 问题、--goal 目标、--purpose 目的和 --changes 改动。
仅在有依据时填 --baseline-run、--resume-run、--reference-run 和 --targets。随原方案一次确认。
用实际分支核对共享提交。查结果时有新证据可用 trainctl annotate ID --ai --fields 补充 result 和 evidence。
任务状态与研究结论分开，缺少证据时保持待验证。用 trainctl view --all --open 查看或编辑台账。

"""


def open_lock(lock_path):
    handle = lock_path.open("a")
    if in_shared(lock_path):
        try:
            os.fchmod(handle.fileno(), 0o660)
        except OSError:
            pass
    return handle


def mkdir_state(folder):
    if in_shared(folder):
        old_umask = os.umask(0o007)
        try:
            folder.mkdir(mode=0o770, parents=True, exist_ok=True)
        finally:
            os.umask(old_umask)
    else:
        folder.mkdir(parents=True, exist_ok=True)


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def git(root, *args):
    return subprocess.check_output([*git_prefix(root), "-C", str(root), *args], stderr=subprocess.PIPE, text=True).strip()


def project_root(path):
    path = Path(path).expanduser().resolve()
    try:
        return Path(git(path, "rev-parse", "--show-toplevel")).resolve()
    except subprocess.CalledProcessError:
        return path


def config():
    value = read_json(CONFIG)
    if value is None:
        raise ValueError(f"缺少本机配置 {CONFIG}")
    return value


def primary_checkout(root):
    try:
        common = (root / git(root, "rev-parse", "--git-common-dir")).resolve()
    except subprocess.CalledProcessError:
        return root
    return common.parent.resolve() if common.name == ".git" else root


def project_paths(value):
    candidates = {Path(value["root"]), Path(value.get("code_root", value["root"]))}
    if value.get("shared_root"):
        candidates.add(Path(value["shared_root"]))
    for host in (value.get("hosts") or {}).values():
        for key in ("repo", "source_repo"):
            if host.get(key):
                p = Path(host[key])
                candidates.add(p)
                if p.parent.name.endswith("Projects"):
                    candidates.add(p.parent)
    resolved = set(candidates)
    for p in candidates:
        if p.exists():
            resolved.add(p.resolve())
    return resolved


def project(path, required=True):
    checkout = project_root(path)
    profiles = [read_json(p) for p in sorted(ACTIVE.glob("*/project.json"))]
    identity = repo_identity(checkout) if (checkout / ".git").exists() else ""
    matches = []
    for entry in profiles:
        explicit = project_paths(entry)
        exact = checkout in explicit
        route = next(((key, value) for key, value in entry.get("worktrees", {}).items()
                      if checkout in {Path(value[k]).resolve() for k in ("local", "shared")}), None)
        registered = entry.get("repository", "")
        if not registered:
            folder = Path(entry.get("code_root", entry["root"]))
            if not folder.exists() and entry.get("shared_origin"):
                folder = Path(entry["hosts"][entry["shared_origin"]]["repo"])
            if folder.exists():
                registered = repo_identity(folder)
        if not (exact or route or (identity and identity == registered)):
            continue
        candidate = dict(entry)
        if registered or identity:
            candidate["repository"] = registered or identity
        if identity and registered and identity != registered:
            if exact or route:
                raise ValueError("当前仓库与已登记 origin 不符")
            continue
        if (checkout / ".git").exists() and entry.get("shared_origin"):
            branch = git(checkout, "branch", "--show-current")
            if route and branch != route[0]:
                if not identity or identity != registered:
                    raise ValueError("工作树分支不匹配，请核对当前分支")
                route = None
            candidate.update(checkout=str(checkout), worktree_branch=branch,
                             local_commit=git(checkout, "rev-parse", "HEAD"))
            if route:
                candidate = routed(candidate, route[1]["shared"])
            elif identity:
                candidate["discover"] = True
        matches.append((2 if route else 1 if exact else 0, candidate))
    if matches:
        priority = max(m[0] for m in matches)
        candidates = [entry for rank, entry in matches if rank == priority]
        if len(candidates) != 1:
            raise ValueError("该仓库对应多个训练项目，请从明确登记的目录发起")
        return candidates[0]
    if required:
        raise ValueError(f"目录尚未启用训练追踪：{checkout}")
    return None


def routed(entry, repo):
    return dict(entry, hosts={k: dict(host, repo=repo, source_repo=repo) for k, host in entry["hosts"].items()})


def resolve_source(entry, commit, create=False):
    origin = entry["hosts"][entry["shared_origin"]]
    if entry.get("checkout"):
        if not entry.get("worktree_branch"):
            raise ValueError("当前工作树未绑定分支，请在指定分支生成方案")
        if git(entry["checkout"], "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)AGENTS.md"):
            raise ValueError("工作树有未提交改动，请先核对训练版本")
    return remote(origin["ssh"], "source", {
        "repo": origin["repo"], "commit": commit, "adapter": entry.get("adapter"),
        "branch": entry.get("worktree_branch"), "local_commit": entry.get("local_commit"),
        "repository": entry.get("repository"), "discover": entry.get("discover"), "create": create,
    })


def add_guidance(root):
    path = root / "AGENTS.md"
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    if "## 训练追踪" not in original:
        with path.open("a", encoding="utf-8") as target:
            target.write(("\n\n" if original else "") + GUIDANCE)


def enable(args):
    root = project_root(args.project)
    current = project(root, required=False)
    if current:
        return current
    if args.profile:
        profile = read_json(Path(args.profile))
    else:
        profiles = config()["profiles"]
        profile = profiles.get(str(root)) or next(
            (value for path, value in profiles.items() if Path(value["root"]).resolve() == root or Path(value.get("code_root", path)).resolve() == root), None
        )
    if not profile:
        raise ValueError("该项目需要远端目录和训练模板，请通过 --profile 指定项目配置")
    name = profile.get("id", "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", name):
        raise ValueError("项目配置中的 id 必须使用小写字母、数字、连字符或下划线")
    owner = Path(profile.get("root", root)).expanduser().resolve()
    code_root = Path(profile.get("code_root", root)).expanduser().resolve()
    if not profile.get("hosts") or root not in {owner, code_root} or not owner.is_dir() or not code_root.is_dir():
        raise ValueError("配置必须匹配当前项目目录，并包含代码目录和已配置的服务器")
    folder = ACTIVE / name
    mkdir_state(folder)
    with open_lock(folder / ".enable.lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (existing := read_json(folder / "project.json")) is not None:
            if existing["root"] != str(owner):
                raise ValueError(f"项目编号 {name} 已关联到 {existing['root']}")
            return existing
        value = {**profile, "root": str(owner), "code_root": str(code_root)}
        if (code_root / ".git").exists():
            value["repository"] = repo_identity(code_root)
        add_guidance(owner)
        write_json(folder / "project.json", value)
    refresh_overview()
    return value


def remote_command(alias, operation, payload):
    if ON_CLUSTER and operation != "health":
        return ["/usr/bin/python3", "-c", SOURCE, operation, json.dumps(payload, ensure_ascii=True)]
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", alias) or alias.startswith("-"):
        raise ValueError("无效的 SSH 别名")
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2", alias,
            shlex.join(["/usr/bin/python3", "-c", SOURCE, operation, json.dumps(payload, ensure_ascii=True)])]


def remote(alias, operation, payload):
    timeout = 900 if operation == "launch" else 180
    result = subprocess.run(remote_command(alias, operation, payload), capture_output=True, text=True, timeout=timeout)
    if (result.returncode == 255 and not ON_CLUSTER and alias == TRAINCTL_SITE.get("origin_ssh") and TRAINCTL_SITE.get("fallback_ssh")
            and operation in {"source", "preflight", "collect", "cancel", "list_artifacts", "mirror_plan", "list_shared_plans"}):
        slurm_meta = (payload.get("slurm") or (payload.get("spec") or {}).get("slurm") or {}) if isinstance(payload, dict) else {}
        if slurm_meta.get("node") in (None, "auto", TRAINCTL_SITE.get("fallback_node")):
            fallback = subprocess.run(remote_command(TRAINCTL_SITE["fallback_ssh"], operation, payload),
                                      capture_output=True, text=True, timeout=timeout)
            if not fallback.returncode:
                return json.loads(fallback.stdout)
    if result.returncode:
        raise ValueError(f"{alias}: {result.stderr.strip() or result.stdout.strip() or result.returncode}")
    return json.loads(result.stdout)


def should_mirror_shared():
    return not ON_CLUSTER and STATE == HOME_STATE


def shared_mirror_ssh():
    for filename in sorted(ACTIVE.glob("*/project.json")):
        value = read_json(filename) or {}
        origin = value.get("shared_origin")
        if origin and origin in (value.get("hosts") or {}):
            return value["hosts"][origin]["ssh"]
    return None


def push_shared_plan(run_id, record):
    if not should_mirror_shared():
        return
    spec = record.get("spec") or {}
    if not spec.get("slurm") or not in_shared(spec["storage"]):
        return
    ssh_alias = shared_mirror_ssh()
    if not ssh_alias:
        return
    try:
        remote(ssh_alias, "mirror_plan", {"id": run_id, "record": record})
    except (OSError, ValueError, subprocess.SubprocessError):
        pass


def pull_shared_plans():
    if not should_mirror_shared():
        return
    ssh_alias = shared_mirror_ssh()
    if not ssh_alias:
        return
    try:
        shared = remote(ssh_alias, "list_shared_plans", {})
    except (OSError, ValueError, subprocess.SubprocessError):
        return
    if not isinstance(shared, dict) or not shared:
        return
    mkdir_state(PLANS)
    for ident, incoming in shared.items():
        if not RUN_ID.fullmatch(ident) or not isinstance(incoming, dict):
            continue
        target = PLANS / f"{ident}.json"
        current = read_json(target)
        if current is None:
            write_json(target, incoming)
        elif (incoming.get("submitted") and not current.get("submitted")) or (
            incoming.get("rejected") and not current.get("rejected")
        ):
            write_json(target, incoming)


def prom(query):
    endpoint = config().get("grafana_query_url")
    if not endpoint:
        raise ValueError("旧版 Grafana 未配置，使用 trainctl cluster 查看 Slurm 资源")
    opener = build_opener(ProxyHandler({}))
    with opener.open(endpoint + "?" + urlencode({"query": query}), timeout=6) as response:
        result = json.load(response)
    if result.get("status") != "success":
        raise ValueError(f"Grafana 查询失败：{query}")
    return [(row["metric"], float(row["value"][1])) for row in result["data"]["result"]]


def cluster_snapshot(entry):
    if entry.get("scheduler") != "lab-slurm":
        raise ValueError("当前项目未配置 lab-slurm")
    data = fetch_status_api(entry.get("cluster_status"), timeout=6)
    configured = {host["node"] for host in entry["hosts"].values()}
    result = {}
    for node, meta in data["slurm_nodes"].items():
        info = data["nodes"].get(node, {})
        age = round(time.time() - info.get("data_timestamp", 0))
        ok = bool(info.get("probe_ok") and info.get("apps_query_ok") and -15 <= age <= 120)
        cards = []
        for gpu in info.get("gpus", []) if ok else []:
            share = gpu.get("colocate", {})
            cards.append({"index": gpu["index"], "util_pct": gpu["util_gpu"],
                          **{k: share.get(k) for k in ("mode", "free_vram_gib", "free_shards", "mps_active")}})
        result[node] = {"configured": node in configured, "state": meta["state"], "reason": meta["reason"],
                        "fresh": ok, "age_s": age, "gpus": cards}
    return {"nodes": result, "pending": sum(j["state"] == "PD" for j in data["jobs"]),
            "note": "空余显存或分片不保证能调度，提交前以 lab-submit 预检为准"}


def gpu_snapshot():
    online = {m["instance"] for m, value in prom('up{job="nvitop"}') if value == 1}
    age = {m["uuid"]: value for m, value in prom("time()-timestamp(gpu_utilization_Percentage)") if "uuid" in m}
    avg = {m["uuid"]: value for m, value in prom("avg_over_time(gpu_utilization_Percentage[5m])") if "uuid" in m}
    gpus = []
    for m, free in prom("gpu_memory_total_MiB - gpu_memory_used_MiB"):
        host, uuid = m.get("instance"), m.get("uuid")
        if host is None or not uuid or not m.get("index", "").isdigit() or not math.isfinite(free):
            continue
        gpus.append({"host": host, "index": int(m["index"]), "uuid": uuid, "free_mib": round(free),
                     "average_load": round(avg[uuid], 1) if math.isfinite(avg.get(uuid, math.nan)) else None,
                     "age_seconds": round(age[uuid], 1) if math.isfinite(age.get(uuid, math.nan)) else None,
                     "online": host in online})
    return sorted(gpus, key=lambda gpu: (gpu["host"], gpu["index"]))


def ast_file(root, commit, path):
    if isinstance(root, dict):
        return ast.parse(root[path], filename=path)
    return ast.parse(git(root, "show", f"{commit}:{path}"))


def mujoco_parameters(root, commit, argv):
    entry = ast_file(root, commit, "scripts/train_mujoco_ppo.py")
    cli = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for node in ast.walk(entry):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
                and node.args and isinstance(node.args[0], ast.Constant)):
            options = {kw.arg: kw.value for kw in node.keywords}
            values = {key: ast.literal_eval(options[key]) for key in ("default", "action") if key in options}
            kind = options.get("type")
            if isinstance(kind, ast.Name) and kind.id in {"int", "float"}:
                values["type"] = {"int": int, "float": float}[kind.id]
            cli.add_argument(ast.literal_eval(node.args[0]), **values)
    parsed = vars(cli.parse_args(argv))
    if parsed.get("log_dir") is not None or parsed.get("smoke_steps"):
        raise ValueError("输出目录由 trainctl 管理。训练模板使用 PPO 轮数")
    required = ("asset_dir", "mesh_dir", "template", "offline_bank")
    if not all(parsed.get(key) for key in required):
        raise ValueError("MuJoCo PPO 需要 asset-dir、mesh-dir、template 和 offline-bank")
    source = ast_file(root, commit, "dexgen/rl/ppo.py")
    cls = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == "PPOConfig")
    ppo_keys = KEYS[2:]
    values = {item.target.id: ast.literal_eval(item.value) for item in cls.body
              if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id in ppo_keys}
    for node in ast.walk(entry):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "PPOConfig":
            values.update({kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg in ppo_keys})
    if parsed.get("poise"):
        if parsed.get("palm_xy_curriculum_iters") or parsed.get("linker_l20_curriculum_v2") or parsed.get("resume_l20_contact_upgrade"):
            raise ValueError("POISE 不支持旧目标课程和旧碰撞升级恢复")
        if not parsed.get("poise_baseline_ppo"):
            config = ast_file(root, commit, "dexgen/poise/ppo.py")
            overrides = next((x for x in config.body if isinstance(x,ast.ClassDef) and x.name=="PoiseConfig"),None)
            calls = [x for x in ast.walk(entry) if isinstance(x,ast.Call)
                     and isinstance(x.func,ast.Name) and x.func.id=="PoiseConfig"]
            if not overrides or len(calls)!=1:
                raise ValueError("无法确认 POISE 配置定义或入口")
            keys = (*ppo_keys, "learning_rate","desired_kl","early_stop_kl","minibatches")
            values.update({x.target.id:ast.literal_eval(x.value) for x in overrides.body
                           if isinstance(x,ast.AnnAssign) and isinstance(x.target,ast.Name) and x.target.id in keys})
            for kw in calls[0].keywords:
                if kw.arg in keys:
                    v=kw.value
                    values[kw.arg] = (parsed[v.attr] if isinstance(v,ast.Attribute)
                        and isinstance(v.value,ast.Name) and v.value.id=="a" else ast.literal_eval(v))
            if values["minibatch_size"]*values["minibatches"] != parsed["num_envs"]*values["horizon_length"]:
                raise ValueError("POISE 小批次总数与采样步数不一致")
        values.update(trainer="DexGenPPOTrainer" if parsed.get("poise_baseline_ppo") else "PoiseTrainer",
                      task="poise", objects=parsed.get("poise_objects"), bps=not parsed.get("poise_no_bps"),
                      grasp=not parsed.get("poise_no_grasp"), velocity=bool(parsed.get("poise_velocity")),
                      adaptive=not parsed.get("poise_fixed"),curriculum_iters=parsed["curriculum_iters"])
    params = {"iterations": parsed["iterations"], "num_envs": parsed["num_envs"], **values, "seed": parsed.get("seed")}
    inputs = [parsed[key] for key in (*required, "resume", "grasp_cache") if parsed.get(key)]
    return params, inputs


def parse_slurm_mem(value):
    if value is None:
        return "auto"
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 1:
            raise ValueError("--mem 需为 auto 或正整数 GiB")
        return value
    text = str(value).strip()
    if text.lower() == "auto":
        return "auto"
    match = re.fullmatch(r"([1-9][0-9]*)\s*(?:[gG](?:i[bB])?)?", text)
    if not match:
        raise ValueError("--mem 需为 auto 或正整数 GiB（如 auto 或 24）")
    return int(match.group(1))


def slurm_candidates(entry, args):
    if args.gpu is not None or args.max_load is not None or args.min_free_mib is not None:
        raise ValueError("Slurm 按资源分配卡号，请改用 --vram 峰值GiB，移除 --gpu/--max-load/--min-free-mib")
    mem_gib = parse_slurm_mem(getattr(args, "mem", "auto"))
    if not args.vram or min(args.vram, args.cpus) < 1:
        raise ValueError("Slurm 需要 --vram，显存、CPU 核数必须为正整数，--mem 为 auto 或正整数 GiB")
    if not re.fullmatch(r"[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]", args.time) or not int(args.time.replace(":", "")):
        raise ValueError("--time 使用 HH:MM:SS 正时长")
    result = []
    for alias, host in entry["hosts"].items():
        if args.host and args.host not in {alias, host["node"], host["ssh"]}:
            continue
        resource = {"node": host["node"], "vram_gib": args.vram, "cpus": args.cpus,
                    "mem_gib": mem_gib, "time": args.time, "type": args.type, "compute": args.compute}
        if getattr(args, "strict_mem", False):
            resource["strict_mem"] = True
        if getattr(args, "exclusive_gpu", False):
            resource["exclusive_gpu"] = True
        if getattr(args, "extra_dirs", ""):
            resource["extra_dirs"] = args.extra_dirs
        if getattr(args, "no_out_dir", False):
            resource["out_dir"] = False
        result.append({"host": alias, "index": "Slurm 分配", "model": host["gpu_model"], "slurm": resource})
    if not result:
        raise ValueError("该服务器没有配置训练环境")
    if not args.host and entry.get("shared_origin"):
        origin = entry["shared_origin"]
        route = next(g for g in result if g["host"] == origin)
        route["model"] = "作业派发时由 Slurm 分配"
        route["slurm"]["node"] = "auto"
        route["slurm"]["eligible"] = {host["node"]: {"python": host["python"], "model": host["gpu_model"],
                                         "alias": alias, "ssh": host["ssh"]}
                                        for alias, host in entry["hosts"].items()}
        return [route]
    return result


def requested_links(args, inputs):
    links = {k: getattr(args, k) for k in ("baseline", "resume", "reference") if getattr(args, k)}
    if not links.get("resume"):
        paths = [p for p in inputs if "/checkpoints/" in p]
        resumed = [part for path in paths for part in Path(path).parts if RUN_ID.fullmatch(part)]
        if len(set(resumed)) == 1:
            links["resume"] = resumed[:1]
    if links:
        known = {row["id"] for row in records()}
        if any(ident not in known for ids in links.values() for ident in ids):
            raise ValueError("关联实验请使用已登记的完整运行编号")
    return links


def plan(args):
    entry = project(args.project)
    origin = entry.get("shared_origin")
    if origin:
        source = resolve_source(entry, args.commit, create=not args.no_confirmation_mail)
        entry = routed(entry, source["repo"])
        commit, root, param_source = source["commit"], source["repo"], source["files"]
    else:
        working_root = project_root(args.project)
        code_root = Path(entry.get("code_root", entry["root"]))
        root = working_root if primary_checkout(working_root) == code_root else code_root
        commit = git(root, "rev-parse", "--verify", f"{args.commit}^{{commit}}")
        if args.commit == "HEAD" and git(root, "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)AGENTS.md"):
            raise ValueError("项目存在未提交的跟踪文件。提交相关源码，或显式选择要训练的 Git 版本")
        param_source = root
    cli = args.training[1:] if args.training[:1] == ["--"] else args.training
    adapter = entry.get("adapter", "mujoco_ppo")
    if adapter == "mujoco_ppo":
        params, inputs = mujoco_parameters(param_source, commit, cli)
        preface, suffix = ["scripts/train_mujoco_ppo.py"], ["--log-dir", "{log_dir}"]
    elif adapter == "dexflex_v4":
        args_cli = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        args_cli.add_argument("--motion-label", choices=("clean_policy_increment_fk","actuator_increment_fk"),
                              default="clean_policy_increment_fk")
        options = args_cli.parse_args(cli)
        if args.parameters:
            raise ValueError("DexFlex v4 直接读取共享脚本参数，无需 --parameters")
        tree=ast_file(param_source,commit,"experiments/l20_contact_v4/train_all.py")
        protocol=ast_file(param_source,commit,"experiments/l20_contact_v4/protocol.py")
        sha=next(ast.literal_eval(x.value) for x in protocol.body if isinstance(x,ast.Assign)
                 and isinstance(x.targets[0],ast.Name) and x.targets[0].id=="EXPERT_SHA")
        groups={n.targets[0].id:{k.arg:k.value for k in n.value.keywords} for n in ast.walk(tree)
                if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Call)
                and n.targets[0].id in ("stage1","stage3","protocol")}
        params={"motion_label":options.motion_label, "expert_sha256":sha}
        for i in (1,2,3,4):
            key=f"stage{i}"
            params[key+"_steps"]=ast.literal_eval(groups[key]["steps"] if i in (1,3) else groups["protocol"][key+"_updates"])
        params["iterations"]=sum(params[f"stage{i}_steps"] for i in (1,2,3,4))
        inputs = entry["inputs"]
        boot="""import os, sys
from pathlib import Path
out,expert,checksum=sys.argv[1:4]
frozen=Path(checksum).parent
os.environ.update(DEXFLEX_DATA_ROOT=out,DEXFLEX_PYTHON=sys.executable,DEXFLEX_DEXGEN_ROOT=str(frozen),
    DEXFLEX_FROZEN_INPUTS=str(frozen/"inputs"),DEXFLEX_GPU=os.environ["CUDA_VISIBLE_DEVICES"])
dataset=Path(out)/"data/l20_contact_v3/expert.pt"
dataset.parent.mkdir(parents=True,exist_ok=True)
if not dataset.exists():dataset.symlink_to(expert)
if not dataset.samefile(expert):raise RuntimeError("Unexpected expert dataset")
os.execv("/bin/bash",["/bin/bash","experiments/l20_contact_v4/run.sh","train_all.py",*sys.argv[4:]])"""
        preface,suffix=["-c",boot,"{log_dir}",*inputs],[]
    elif adapter == "command":
        if not args.parameters:
            raise ValueError("通用训练入口需要提供五项实际参数的 --parameters JSON")
        params, inputs = json.loads(args.parameters), entry.get("inputs", [])
        preface, suffix = entry["command"], []
        if any("{log_dir}" in word for word in cli) or "{log_dir}" not in preface:
            raise ValueError("通用训练入口必须将 {log_dir} 作为配置中的独立参数")
    else:
        raise ValueError(f"不支持的训练入口：{adapter}")
    required_keys = [f"stage{i}_steps" for i in range(1,5)] if adapter=="dexflex_v4" else KEYS
    if any(type(params.get(key)) is not int or params[key] <= 0 for key in required_keys):
        raise ValueError(f"以下训练参数必须是正整数：{', '.join(KEYS)}")
    if entry.get("scheduler") == "lab-slurm":
        if adapter not in ("mujoco_ppo", "dexflex_v4", "command"):
            raise ValueError("该 Slurm 适配仅支持 MuJoCo PPO、DexFlex v4 与通用 command 入口")
        candidates = slurm_candidates(entry, args)
    else:
        if entry.get("scheduler") or args.vram or args.min_free_mib is None:
            raise ValueError("请核对项目 scheduler 和 --min-free-mib 配置")
        if args.max_load is None:
            args.max_load = 60
        if args.min_free_mib <= 0 or not 0 <= args.max_load <= 100:
            raise ValueError("显存需求必须大于零，GPU 负载上限为 0–100")
        snapshot = gpu_snapshot()
        def eligible(gpu):
            return (gpu["host"] in entry["hosts"] and (not args.host or gpu["host"] == args.host)
                    and (args.gpu is None or gpu["index"] == args.gpu)
                    and gpu["online"] and gpu["free_mib"] >= args.min_free_mib
                    and gpu["age_seconds"] is not None and -5 <= gpu["age_seconds"] <= 45
                    and gpu["average_load"] is not None and gpu["average_load"] <= args.max_load)

        candidates = sorted((gpu for gpu in snapshot if eligible(gpu)),
                            key=lambda gpu: (gpu["average_load"], -gpu["free_mib"]))
    skipped = []
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    preview = []
    for gpu in candidates:
        node = entry["hosts"][gpu["host"]]
        spec = {"id": run_id, "project": entry["id"], "project_root": str(root), "host": gpu["host"],
                "ssh": node["ssh"], "repo": node["repo"], "storage": node["storage"],
                "commit": commit, "adapter": adapter, "purpose": args.purpose, "changes": args.changes,
                "parameters": params, "inputs": inputs, "min_free_mib": args.min_free_mib,
                "max_load": args.max_load, "disk_gib": node.get("disk_gib", 20), "gpus": [gpu],
                "created_at": datetime.now(timezone.utc).isoformat()}
        spec["repository"] = source["repository"] if origin else repo_identity(root)
        spec["branch"] = source["branch"] if origin else git(root, "branch", "--show-current")
        spec["title"] = args.title or args.purpose.split("（")[0][:42]
        spec["situation"] = args.situation or "背景待补充"
        spec["task"] = args.goal or args.purpose
        spec["action"] = args.changes
        spec["targets"] = json.loads(args.targets)
        spec["links"] = requested_links(args, inputs)
        from journal import validate
        validate({k: spec[k] for k in ("title", "situation", "task", "action", "targets", "links")})
        directory = Path(node["storage"]) / run_id
        if "slurm" in gpu:
            spec["slurm"] = gpu["slurm"]
            spec.pop("min_free_mib")
            spec.pop("max_load")
            directory /= "job"
        output = str(directory / "training")
        spec["argv"] = [node["python"], *(output if word == "{log_dir}" else word for word in preface + cli + suffix)]
        try:
            result = remote(node["ssh"], "preflight", spec)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            skipped.append(str(exc))
            continue
        if "slurm" in spec:
            spec["allocation"] = result
            if spec["slurm"]["node"] == "auto":
                gpu["candidates"] = {n: spec["slurm"]["eligible"][n]["model"] for n in result["targets"]}
                spec["submit_host"] = spec["host"]
        preview.append((spec, result))
        if len(preview) == 2 and entry.get("scheduler") != "lab-slurm":
            break
    if not preview:
        raise ValueError("没有满足已配置训练环境和资源要求的显卡。"
                         + (" " + "；".join(dict.fromkeys(skipped)) if skipped else ""))
    if entry.get("scheduler") == "lab-slurm":
        preview.sort(key=lambda row: "queuing" in row[1]["routing"])
    spec, checked = preview[0]
    mkdir_state(PLANS)
    confirmation_mail = not args.no_confirmation_mail
    plan_record = {"spec": spec, "submitted": False, "confirmation_mail": confirmation_mail}
    write_json(PLANS / f"{run_id}.json", plan_record)
    push_shared_plan(run_id, plan_record)
    return {"plan_id": run_id, "status": "awaiting_confirmation",
            **{k: spec[k] for k in ("title", "situation", "task", "action", "targets", "links", "repository", "branch")},
            "confirmation_expires_at": confirmation_deadline(spec).isoformat(),
            "confirmation_mail": confirmation_mail,
            **({"job_name": job_name(spec)} if spec.get("slurm") else {}),
            "placement": {**spec["gpus"][0], "host": "auto"} if spec.get("submit_host") else spec["gpus"][0], "checked": checked, "purpose": args.purpose, "changes": args.changes,
            "commit": commit, "parameters": params, "command": shlex.join(spec["argv"]),
            "source_repo": spec["repo"], "submission_host": spec["ssh"],
            "remote_directory": str(run_path(spec)),
            "alternative": preview[1][0]["gpus"][0] if len(preview) > 1 else None,
            "unavailable": list(dict.fromkeys(skipped))}


def plan_file(run_id):
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("无效的运行编号")
    path = PLANS / f"{run_id}.json"
    if not path.is_file():
        pull_shared_plans()
    if not path.is_file():
        raise ValueError(f"未找到方案 {run_id}")
    return path


def confirmation_deadline(spec):
    return datetime.fromisoformat(spec["created_at"]) + timedelta(minutes=30)


def start(args):
    path = plan_file(args.id)
    if args.confirm != args.id:
        raise ValueError("确认值必须与用户已确认的方案编号一致")
    with open_lock(path.with_suffix(".lock")) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        value = read_json(path)
        spec = value["spec"]
        active = project(args.project)
        if active["id"] != spec["project"]:
            raise ValueError("此方案属于其他项目")
        if active.get("scheduler") == "lab-slurm" and not spec.get("slurm"):
            raise ValueError("旧直连方案已失效，请使用 Slurm 重新规划")
        if spec.get("slurm") and spec.get("branch") and not value.get("submitted"):
            source = resolve_source(active, spec["commit"])
            if source["branch"] != spec["branch"] or source["repo"] != spec["repo"]:
                raise ValueError("分支或共享工作树已变化，请在原工作树重新核对")
            active = routed(active, source["repo"])
        if spec.get("slurm"):
            host = active["hosts"].get(spec["host"], {})
            if (active.get("scheduler") != "lab-slurm" or (spec["slurm"]["node"] != "auto" and host.get("node") != spec["slurm"]["node"])
                    or any(host.get(key) != spec[key] for key in ("repo", "ssh", "storage"))
                    or host.get("python") != spec["argv"][0]):
                raise ValueError("集群或项目配置已变化，请重新规划并确认")
            if spec["slurm"]["node"] == "auto":
                eligible = {v["node"]: {"python":v["python"], "model":v["gpu_model"],
                            "alias":k, "ssh":v["ssh"]} for k,v in active["hosts"].items()}
                if (active.get("shared_origin") != spec["host"] or eligible != spec["slurm"]["eligible"]
                        or any(v["repo"] != spec["repo"] or v["storage"] != spec["storage"]
                               for v in active["hosts"].values())):
                    raise ValueError("候选范围或环境已变化，请重新规划")
        if spec.get("slurm") and value["submitted"]:
            record = sync_plan(spec)
            if not record:
                raise ValueError("提交结果待核对，禁止重复提交，请先核对远端回执和作业队列")
            return {"id": spec["id"], "existing": True, "job_id": record.get("job_id"), "status": record["status"]}
        if value.get("rejected"):
            raise ValueError("方案已被拒绝，请刷新选卡后重新确认")
        if datetime.now(timezone.utc) > confirmation_deadline(spec):
            remote_state = remote(spec["ssh"], "collect", spec) if value["submitted"] else {}
            if remote_state and (remote_state.get("start") or remote_state.get("end")):
                return {"id": spec["id"], "existing": True}
            raise ValueError("方案已超过 30 分钟，请刷新选卡后重新确认")
        value["submitted"] = True
        write_json(path, value)
        push_shared_plan(spec["id"], value)
        try:
            answer = remote(spec["ssh"], "launch", {"spec": spec, "source": SOURCE})
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if not spec.get("slurm"):
                raise
            raise ValueError(f"提交状态待核对，请勿重提。查询 {spec['id']} 或作业 tc-{spec['id'].split('-')[-1]}。{exc}") from exc
        if "declined" in answer:
            value.update(submitted=False, rejected=True)
            write_json(path, value)
            push_shared_plan(spec["id"], value)
            raise ValueError(answer["declined"])
    try:
        record = None
        for _ in range(5):
            record = sync_plan(spec)
            if record:
                break
            time.sleep(0.2)
        answer["status"] = record["status"] if record else "submitted"
        if record and record.get("job_id"):
            answer["job_id"] = record["job_id"]
        refresh_overview()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        answer["sync_pending"] = str(exc)
    return answer


def archive_path(spec):
    return ACTIVE / spec["project"] / "runs" / spec["id"]


def fetch_file(spec, item, target):
    mkdir_state(target.parent)
    with NamedTemporaryFile(dir=target.parent, delete=False) as file:
        if in_shared(target):
            os.fchmod(file.fileno(), 0o660)
        path = Path(file.name)
        try:
            if "source" in item and "mtime_ns" in item:
                command = remote_command(spec["ssh"], "export_video", item)
            else:
                command = remote_command(spec["ssh"], "fetch", {"spec": spec, "name": item["path"]})
            result = subprocess.run(command, stdout=file, stderr=subprocess.PIPE, timeout=900)
            if result.returncode:
                raise ValueError(result.stderr.decode(errors="replace").strip() or "文件传输失败")
            file.flush()
            if path.stat().st_size != item["bytes"]:
                raise ValueError("远端文件大小发生变化，请重新获取")
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)


def write_summary(folder, record):
    state = {"completed": "训练完成", "interrupted": "训练中断", "failed": "训练失败"}[record["status"]]
    rounds = record["completed_rounds"]
    detail = f"，完成 {rounds} 轮" if rounds is not None else ""
    reason = f"。{record['reason']}" if record["reason"] else ""
    lines = [f"# {record['id']}", "", f"{state}{detail}{reason.rstrip('。')}。", ""]
    if record.get("slurm"):
        lines.extend([f"Slurm 作业 {record.get('job_id', '未知')} · {record['slurm']['node']}", ""])
    for key, value in list(record["metrics"].items())[:3]:
        first_value = record.get("initial_metrics", {}).get(key)
        change = f"首轮 {first_value:g} → 末轮 " if first_value is not None and first_value != value else ""
        lines.append(f"- {LABELS.get(key, key)} {change}{value:g}")
    if not record["metrics"]:
        lines.append("- 逐轮指标尚未产出。")
    lines.extend(["", f"远端目录 {record['host']}:{record['remote_directory']}"])
    for file in record["artifacts"]:
        path = file["path"]
        if path.endswith("train.log") or path.endswith(("latest.pt", "completed.json")):
            lines.append(f"- {path}")
    summary_path = folder / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if in_shared(summary_path):
        summary_path.chmod(0o660)


def sync_plan(spec):
    folder = archive_path(spec)
    record_path = folder / "run.json"
    old = read_json(record_path)
    active_states = {"running", "queued", "unconfirmed"}
    if old is None or old["status"] in active_states:
        snapshot = remote(spec["ssh"], "collect", spec)
        if not snapshot and spec.get("slurm"):
            snapshot = {"start": None, "end": None, "scheduler": {"status": "unconfirmed",
                        "job_name": job_name(spec), "slurm_state": "UNKNOWN"}}
        if not snapshot or not (snapshot["start"] or snapshot["end"] or snapshot.get("scheduler")):
            return None
        mkdir_state(folder)
        with open_lock(folder / ".sync.lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            old = read_json(record_path)
            if spec.get("slurm") and (old is None or old["status"] in active_states):
                current = {**spec, **snapshot["scheduler"], **(snapshot["start"] or {}),
                           "remote_directory": str(run_path(spec))}
                if old != current:
                    write_json(record_path, current)
                old = current
            if old is None:
                baseline = {**spec, "status": "running", **(snapshot["start"] or {}),
                            "remote_directory": str(Path(spec["storage"]) / spec["id"])}
                if snapshot["start"]:
                    write_json(record_path, baseline)
                old = baseline
            if old["status"] in active_states and snapshot["end"]:
                old = {**old, **snapshot["end"]}
                write_summary(folder, old)
                write_json(record_path, old)
    if old["status"] not in active_states:
        archive = folder / "archive.json"
        with open_lock(folder / ".artifacts.lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            marked = set(read_json(archive) or [])
            for item in old["artifacts"]:
                if item["light"] and item["path"] not in marked:
                    fetch_file(spec, item, folder / "files" / item["path"])
                    marked.add(item["path"])
                    write_json(archive, sorted(marked))
            if not (folder / "curves.svg").exists():
                from view import curves
                curves(folder)
    return old


def sync_journal(days=30):
    if STATE != DEFAULT_STATE.resolve():
        return
    from bridge import sync
    sync(STATE, ACTIVE, TRAINCTL_SITE, shared_mirror_ssh(), ON_CLUSTER, days)


def refresh_overview():
    from view import refresh
    refresh(STATE, ACTIVE, records())


def sync_gmail(rows):
    if ON_CLUSTER:
        return {}
    from mail_notify import credentials, deliver, eligible, settings

    config = settings(CONFIG.parent)
    if config is None or config.get("transport") == "thunderbird":
        return {}
    sender = credentials(CONFIG.parent)
    if sender is None:
        return {}
    errors = {}
    for row in rows:
        try:
            if not row.get("external") and not row.get("mirrored") and eligible(row, config):
                deliver(archive_path(row), row, config, sender)
        except (OSError, ValueError) as exc:
            errors[row["id"]] = str(exc)
    return errors


def mail(args):
    if ON_CLUSTER:
        raise ValueError("邮件功能请在本机运行")
    from mail_notify import configure, credentials, eligible, settings

    config = settings(CONFIG.parent)
    transport = config.get("transport", "gmail_smtp") if config else None
    if args.mail_operation == "test":
        from thunderbird_host import queue_test
        return queue_test(config)
    if args.mail_operation == "setup":
        if transport == "thunderbird":
            raise ValueError("已切换至 Thunderbird 发信，请在 Thunderbird 中安装本机训练通知扩展")
        return configure(CONFIG.parent, args.sender)
    if config is None:
        return {"enabled": False}
    result = {"enabled": True, "recipient": config["recipient"],
              "transport": transport, "pending": 0, "sent": 0}
    if transport == "thunderbird":
        check = read_json(STATE / "thunderbird-mail-status.json") or {}
        checked_at = check.get("checked_at")
        connected = bool(checked_at and
                         (datetime.now(timezone.utc) - datetime.fromisoformat(checked_at)).total_seconds() < 180)
        result.update(sender=config["sender"], thunderbird_connected=connected,
                      sender_configured=connected and check.get("sender_identity_found", False))
        from thunderbird_host import confirmation_counts
        result["confirmations"] = confirmation_counts()
    else:
        result["sender_configured"] = credentials(CONFIG.parent) is not None
    for row in records():
        if not row.get("external") and not row.get("mirrored") and eligible(row, config):
            delivery = read_json(archive_path(row) / "gmail-delivery.json") or {}
            state = "sent" if delivery.get("status") == "sent" else "pending"
            result[state] += 1
    return result


def sync(_args):
    pull_shared_plans()
    errors = {}
    for path in sorted(PLANS.glob("*.json")):
        try:
            plan_record = read_json(path)
            if plan_record["submitted"]:
                sync_plan(plan_record["spec"])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            errors[path.stem] = str(exc)
    try:
        sync_journal()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        errors["journal"] = str(exc)
    rows = records()
    from view import refresh
    refresh(STATE, ACTIVE, rows)
    try:
        mail_errors = sync_gmail([r for r in rows if not r.get("external") and not r.get("mirrored")])
    except (OSError, ValueError, KeyError) as exc:
        mail_errors = {"configuration": str(exc)}
    if errors or mail_errors:
        print(json.dumps({"errors": errors, "mail_errors": mail_errors}, ensure_ascii=False), file=sys.stderr)
    return {"errors": errors, "mail_errors": mail_errors}


def records(entry=None):
    from journal import combine, external_records
    from bridge import progress
    rows = [read_json(file) for file in ACTIVE.glob("*/runs/*/run.json")]
    tracked = {row["id"]: row for row in rows}
    for path in (STATE / "mirrored-runs").glob("*/*.json"):
        snapshot = read_json(path)
        local = tracked.get(path.stem)
        if not local or progress(snapshot) > progress(local):
            tracked[path.stem] = dict(snapshot, mirrored=True)
    rows = list(tracked.values())
    rows.extend(external_records(STATE, ACTIVE, rows))
    merged = combine(STATE, rows)
    return sorted((r for r in merged if not entry or r["project"] == entry["id"]),
                  key=lambda r: r.get("actual_started_at") or r.get("submitted_at") or r["id"], reverse=True)


def annotate(args):
    from journal import revise
    row = next((r for r in records() if r["id"] == args.id), None)
    if not row:
        raise ValueError("未找到运行记录")
    fields = json.loads(args.fields)
    check_edit(row, fields)
    event = revise(STATE, args.id, fields, "ai" if args.ai else "manual", row["heads"])
    refresh_overview()
    return event


def check_edit(row, fields):
    from journal import validate
    validate(fields)
    if not row.get("external") and set(fields) & {"project", "branch", "remote_directory", "repository"}:
        raise ValueError("原始训练项目、分支和目录不可编辑")
    if "project" in fields and fields["project"] != "inbox" and not (ACTIVE / fields["project"] / "project.json").is_file():
        raise ValueError("请选择已登记项目")
    if "links" in fields:
        ids = {r["id"] for r in records()} - {row["id"]}
        if any(v not in ids for group in fields["links"].values() for v in group):
            raise ValueError("请关联其他已登记实验")


def discover(args):
    if not 1 <= args.days <= 365:
        raise ValueError("回溯天数应为 1–365")
    sync_journal(args.days)
    refresh_overview()
    return [r for r in records() if r.get("external")]


def show_runs(args):
    entry = None if args.all else project(args.project)
    if args.refresh:
        pull_shared_plans()
        for path in sorted(PLANS.glob("*.json")):
            value = read_json(path)
            spec = value["spec"]
            if value["submitted"] and (not entry or spec["project"] == entry["id"]):
                sync_plan(spec)
        try:
            sync_journal()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"共享补录暂未同步：{exc}", file=sys.stderr)
        refresh_overview()
    return records(entry)


def cancel(args):
    value = read_json(plan_file(args.id))
    spec = value["spec"]
    if not spec.get("slurm") or not value["submitted"] or spec["project"] != project(args.project)["id"]:
        raise ValueError("仅支持本项目已提交的 Slurm 作业")
    record = read_json(archive_path(spec) / "run.json")
    if not record or record.get("job_id") != args.confirm_job or record["status"] not in {"running", "queued"}:
        raise ValueError("请核对本机记录中的活动作业 JobID")
    return remote(spec["ssh"], "cancel", {"spec": spec, "job_id": args.confirm_job})


def fetch_video(row, name):
    """Resolve a listed artifact, never a client-supplied filesystem path."""
    from videos import cache_path
    from worker import VIDEO_SUFFIXES
    if not isinstance(name, str) or Path(name).suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError("请选择已登记的视频")
    item = next((v for v in row.get("linked_videos", []) if v["path"] == name), None)
    if item:
        target = cache_path(STATE, item)
        spec = {"ssh": shared_mirror_ssh()}
        if not spec["ssh"] and not ON_CLUSTER:
            raise ValueError("请先核对共享端 SSH 配置")
    else:
        item = next((v for v in row.get("artifacts", []) if v["path"] == name and v.get("media")), None)
        if not item or row.get("external"):
            raise ValueError("未找到此视频，请刷新列表")
        spec = read_json(plan_file(row["id"]))["spec"]
        target = archive_path(spec) / "files" / name
    if target.resolve() != target or ACTIVE not in target.parents or ".." in target.parts:
        raise ValueError("视频缓存路径无效")
    if not target.is_file() or target.stat().st_size != item["bytes"]:
        fetch_file(spec, item, target)
        refresh_overview()
    return target


def fetch(args):
    row = next((row for row in records() if row["id"] == args.id), None)
    linked = row.get("linked_videos", []) if row else []
    if row and (row.get("external") or linked):
        if project(args.project)["id"] != row["project"]:
            raise ValueError("此运行属于其他项目")
        if any(item["path"] == args.artifact for item in linked):
            return {"local_path": str(fetch_video(row, args.artifact))}
        if row.get("external") or row.get("mirrored"):
            if args.artifact is not None:
                raise ValueError("请使用视频列表中的相对路径")
            return linked
    spec = read_json(plan_file(args.id))["spec"]
    if project(args.project)["id"] != spec["project"]:
        raise ValueError("此运行属于其他项目")
    current = {item["path"]: item for item in remote(spec["ssh"], "list_artifacts", spec)}
    if args.artifact is None:
        return sorted([*current.values(), *linked], key=lambda item: (not item["media"], item["path"]))
    if args.artifact not in current:
        raise ValueError("请使用产物列表中的相对路径")
    item = current[args.artifact]
    target = archive_path(spec) / "files" / item["path"]
    fetch_file(spec, item, target)
    refresh_overview()
    return {"local_path": str(target)}


def view(args):
    from view import firefox_folder, refresh
    entry = None if args.all else project(args.project, required=False)
    if not ON_CLUSTER:
        from dashboard import ORIGIN
        page = f"overview-{entry['id'] if entry else 'all'}.html"
        url = ORIGIN + "/" + page
        if STATE == HOME_STATE:
            try:
                with build_opener(ProxyHandler({})).open(url, timeout=2) as response:
                    if b"trainctl-editor" in response.read(1024):
                        if args.open:
                            subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        return {"url": url, "path": str(STATE / page)}
            except OSError:
                pass
    destination = firefox_folder(STATE) if not ON_CLUSTER else None
    if destination is not None:
        refresh(STATE, ACTIVE, records())
        name = entry["id"] if entry else "all"
        html_path = destination / f"overview-{name}.html"
        if args.open:
            subprocess.run(["systemd-run", "--user", "--quiet", "--collect",
                            "/usr/bin/firefox", "--new-tab", html_path.as_uri()], check=True)
        return {"path": str(html_path), "archive_path": str(STATE / html_path.name)}
    refresh(STATE, ACTIVE, records())
    html_path = STATE / ("overview-" + (entry["id"] if entry else "all") + ".html")
    if args.open:
        subprocess.Popen(["xdg-open", str(html_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"path": str(html_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    operations = {name: sub.add_parser(name) for name in
                  ("enable", "project", "cluster", "gpus", "health", "plan", "start", "cancel", "sync", "list", "fetch", "view")}
    for name in ("enable", "project", "cluster", "plan", "start", "cancel", "list", "fetch", "view"):
        operations[name].add_argument("--project", default=str(Path.cwd()), help="项目文件夹")
    operations["enable"].add_argument("--profile", help="项目 JSON 配置文件")
    operations["health"].add_argument("host", help="Grafana 主机名")
    note = sub.add_parser("annotate", help="追加修订，保留原始记录")
    note.add_argument("id")
    note.add_argument("--fields", required=True, help="JSON 对象")
    note.add_argument("--ai", action="store_true", help="自动整理，不覆盖人工修订")
    find = sub.add_parser("discover", help="发现个人 Slurm 账户的其他作业")
    find.add_argument("--days", type=int, default=30)
    sub.add_parser("serve", help="只监听本机的可编辑实验页面")
    planner = operations["plan"]
    planner.add_argument("--title", help="实验短标题")
    planner.add_argument("--situation", help="问题背景")
    planner.add_argument("--goal", help="实验目标")
    planner.add_argument("--targets", default="[]", help="训练指标目标 JSON 数组")
    for kind in ("baseline", "reference", "resume"):
        planner.add_argument("--" + kind + "-run", dest=kind, action="append", help="关联的运行编号")
    planner.add_argument("--purpose", required=True)
    planner.add_argument("--changes", required=True)
    planner.add_argument("--min-free-mib", type=int, help="仅旧式直连项目")
    planner.add_argument("--vram", type=int, help="Slurm 单卡峰值显存 GiB，含余量")
    planner.add_argument("--cpus", type=int, default=2, help="每任务 CPU 核数（默认 2，对齐 MAX_TRES 计费）")
    planner.add_argument("--mem", default="auto", help="主机内存：auto（默认，冷启动 8 GiB 弹性扩容）或正整数 GiB")
    planner.add_argument("--strict-mem", action="store_true", help="将指定内存作为严格硬上限，禁止弹性扩容")
    planner.add_argument("--exclusive-gpu", action="store_true", help="强制申请整卡独占（仅超共享上限或隔离基准测试使用）")
    planner.add_argument("--extra-dirs", default="", help="冒号分隔的外部目录，自动授予 _labmps 读取遍历 ACL")
    planner.add_argument("--no-out-dir", action="store_true", help="禁用 /shared 训练输出的本地存储池优先路由")
    planner.add_argument("--time", default="24:00:00", help="Slurm 时限 HH:MM:SS")
    planner.add_argument("--type", choices=["C", "CG"], default="C")
    planner.add_argument("--compute", choices=["auto", "light", "normal", "heavy"], default="auto")
    planner.add_argument("--max-load", type=int)
    planner.add_argument("--no-confirmation-mail", action="store_true", help="只读预检时跳过确认邮件")
    planner.add_argument("--commit", default="HEAD")
    planner.add_argument("--host", help="省略时使用四节点自动调度，指定时仅使用该节点")
    planner.add_argument("--gpu", type=int)
    planner.add_argument("--parameters", help="通用命令入口的实际训练参数 JSON")
    planner.add_argument("training", nargs=argparse.REMAINDER)
    operations["start"].add_argument("id")
    operations["start"].add_argument("--confirm", required=True)
    operations["cancel"].add_argument("id")
    operations["cancel"].add_argument("--confirm-job", required=True, help="核对待取消的 Slurm JobID")
    operations["list"].add_argument("--refresh", action="store_true", help="先同步远程作业状态")
    operations["list"].add_argument("--all", action="store_true")
    operations["fetch"].add_argument("id")
    operations["fetch"].add_argument("artifact", nargs="?")
    operations["view"].add_argument("--all", action="store_true")
    operations["view"].add_argument("--open", action="store_true")
    mail_parser = sub.add_parser("mail", help="Gmail 训练结束通知")
    mail_commands = mail_parser.add_subparsers(dest="mail_operation", required=True)
    mail_commands.add_parser("status", help="查看收件、发件及投递状态")
    mail_commands.add_parser("test", help="向当前配置的收件地址排队一封测试邮件")
    mail_commands.add_parser("setup", help="从本机终端配置 Gmail 发件账号").add_argument("sender", nargs="?")
    args = parser.parse_args()
    from dashboard import serve
    actions = {"annotate": annotate, "discover": discover, "serve": lambda _: serve(), "enable": enable, "project": lambda a: project(a.project, required=False) or
               {"enabled": False, "root": str(project_root(a.project))},
               "cluster": lambda a: cluster_snapshot(project(a.project)),
               "gpus": lambda _: gpu_snapshot(), "health": lambda a: remote(config()["hosts"][a.host], "health", {}),
               "plan": plan, "start": start, "sync": sync, "mail": mail,
               "cancel": cancel, "list": show_runs, "fetch": fetch, "view": view}
    try:
        print_json(actions[args.operation](args))
    except (OSError, ValueError, KeyError, SyntaxError, subprocess.SubprocessError) as exc:
        print(getattr(exc, "stderr", None) or str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
