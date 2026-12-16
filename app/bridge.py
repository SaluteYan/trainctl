"""Local and shared ledger interchange. Only immutable notes and compact records cross hosts."""
import json
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone


def accounting(account, days=30):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", account):
        raise ValueError("请配置个人 Slurm 账号")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    fields = "JobID,JobName%120,Account,State%40,NodeList,Submit,Start,End,Cluster,WorkDir%400,StdOut%400"
    rows = subprocess.check_output(["sacct", "-aX", "-nP", "-A", account, "-S", start, "-o", fields],
                                   text=True, timeout=30)
    result = {}
    for line in rows.splitlines():
        fields = line.split("|")
        if len(fields) != 11:
            continue
        jid, name, owner, raw, node, submit, started, ended, cluster, cwd, stdout = fields
        if owner != account or not jid.isdigit() or not raw or name.startswith(("tc-", "legacy-gpu-hold-")):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", cluster):
            continue
        status = raw.split()[0].rstrip("+")
        if status == "COMPLETED":
            stage = "completed"
        elif status in ("CANCELLED", "PREEMPTED", "TIMEOUT", "REVOKED"):
            stage = "interrupted"
        elif status in ("PENDING", "CONFIGURING", "REQUEUED"):
            stage = "queued"
        elif status in ("RUNNING", "STOPPED", "SUSPENDED", "COMPLETING"):
            stage = "running"
        else:
            stage = "failed"
        ident = f"slurm-{cluster}-{jid}"
        result[ident] = dict(id=ident, job_name=name, job_id=jid, account=account, status=stage,
                             purpose=name, slurm_state=status, host=node or "auto", cwd=cwd, stdout=stdout,
                             remote_directory=str(Path(stdout).parent) if stdout.startswith("/shared/") else "",
                             submitted_at=iso(submit), actual_started_at=iso(started), actual_ended_at=iso(ended))
    return result


def iso(value):
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc).isoformat()
    except ValueError:
        return None


def inventory(state):
    return {p.stem: json.loads(p.read_text()) for p in (state / "journal").glob("*/*.json")
            if re.fullmatch("[a-f0-9]{32}", p.stem)}


def import_events(state, values, shared=False):
    from worker import write_json
    from journal import validate
    for key, event in values.items():
        if event["revision"] != key or not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("修订编号不匹配")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,139}", event["id"]):
            raise ValueError("无效运行号")
        validate(event["fields"])
        folder = state / "journal" / event["id"]
        folder.mkdir(mode=0o770 if shared else 0o700, exist_ok=True, parents=True)
        path = folder / (key + ".json")
        if not path.exists():
            write_json(path, event)
        elif json.loads(path.read_text()) != event:
            raise ValueError("同一修订编号出现不同内容，已保留本机版本")


def reports(state):
    """Index lightweight reports under registered project log roots."""
    from worker import read_json
    roots = set()
    for profile in (state / "projects").glob("*/project.json"):
        item = read_json(profile)
        if item.get("shared_origin"):
            storage = Path(item["hosts"][item["shared_origin"]]["storage"])
            if storage.name == "trainctl" and "logs" in storage.parts:
                roots.add(storage.parent)
    found = {}
    for root in roots:
        for pattern in ("*/out/eval*.json", "*/eval*.json", "trainctl/*/job/training/videos/*summary*.json"):
            for p in sorted(root.glob(pattern)):
                try:
                    if p.is_symlink() or p.stat().st_size > 4 * 1024**2:
                        continue
                    obj = read_json(p)
                    if not isinstance(obj, dict):
                        continue
                    rid = obj.get("run_id")
                    ck = obj.get("checkpoint")
                    if isinstance(ck, dict):
                        ck = ck.get("path")
                    matches = re.findall(r"/(\d{8}T\d{6}-[0-9a-f]{12})/", str(ck))
                    if not rid and len(matches) == 1:
                        rid = matches[0]
                    if not isinstance(rid, str) or not re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{12}", rid):
                        continue
                    if matches and any(i != rid for i in matches):
                        continue
                    stats = []
                    for label, values in (obj.get("rollout_summaries") or obj).items():
                        if not isinstance(values, dict):
                            continue
                        rate = values.get("episode_goal_sr_pct", values.get("episode_at_least_1_goal_sr_pct"))
                        if type(rate) in (float, int) and 0 <= rate <= 100:
                            metric = "回合达标率" if "episode_goal_sr_pct" in values else "至少一次达标率"
                            stats.append(dict(source=str(p), label=label, rate=rate, metric=metric,
                                              n=values.get("episodes", values.get("num_episodes")),
                                              step=obj.get("checkpoint_iteration")))
                    videos = [str(p.parent / v["file"]) for v in obj.get("videos", [])
                              if isinstance(v, dict) and isinstance(v.get("file"), str)
                              and Path(v["file"]).name == v["file"] and (p.parent / v["file"]).is_file()]
                    found.setdefault(rid, []).append(dict(source=str(p), stats=stats, videos=videos,
                        at=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()))
                except (OSError, ValueError, AttributeError, TypeError):
                    continue
    return found


def progress(row):
    """A stale queue receipt must never hide a terminal run on another machine."""
    stage = {"unconfirmed": 0, "queued": 1, "running": 2, "completed": 3,
             "failed": 3, "interrupted": 3}.get(row.get("status"), 0)
    return stage, row.get("completed_rounds") or 0


def snapshots_for(active):
    from worker import read_json
    for p in active.glob("*/runs/*/run.json"):
        row = read_json(p)
        if row.get("id") == p.parent.name:
            yield {key: value for key, value in row.items()
                   if key not in ("argv", "artifacts", "inputs", "project_root")}


def import_snapshots(state, entries):
    from worker import read_json, write_json
    snapshots = state / "mirrored-runs"
    for run in entries:
        if not re.fullmatch(r"\d{8}T\d{6}-[a-f0-9]{12}", run["id"]):
            raise ValueError("无效运行编号")
        if not re.fullmatch("[a-z0-9_-]+", run["project"]):
            raise ValueError("无效项目")
        directory = snapshots / run["project"]
        directory.mkdir(mode=0o770, parents=True, exist_ok=True)
        target = directory / (run["id"] + ".json")
        prior = read_json(target)
        if prior and progress(prior) > progress(run):
            continue
        if prior != run:
            write_json(target, run)


def exchange(state, request):
    from worker import write_json, read_json
    shared = request["shared"]
    import_events(state, request["events"], shared)
    import_snapshots(state, request["snapshots"])
    jobs = read_json(state / "external-jobs.json") or {}
    if request.get("account"):
        updated = {**jobs, **accounting(request["account"], request.get("days", 30))}
        if updated != jobs:
            write_json(state / "external-jobs.json", updated)
        jobs = updated
    report_file = state / "linked-reports.json"
    indexed = read_json(report_file) or {}
    current_reports = reports(state)
    for ident, incoming in current_reports.items():
        merged = {item["source"]: item for item in indexed.get(ident, [])}
        merged.update({item["source"]: item for item in incoming})
        indexed[ident] = list(merged.values())
    if read_json(report_file) != indexed:
        write_json(report_file, indexed)
    from videos import index
    personal = {k: v for k, v in jobs.items() if v.get("account") == request.get("account")}
    videos = index(state, personal, current_reports)
    catalog = state / "linked-videos.json"
    if read_json(catalog) != videos:
        write_json(catalog, videos)
    return {"events": {k: v for k, v in inventory(state).items() if k not in request["events"]},
            "snapshots": list(snapshots_for(state / "projects")),
            "jobs": personal, "videos": videos,
            "reports": indexed}


def sync(state, active, site, alias, on_cluster, days=30):
    from worker import write_json, read_json
    if not alias or not site.get("shared"):
        return
    account = site.get("slurm_account")
    request = {"events": {}, "snapshots": [], "shared": True, "account": account, "days": days}
    if on_cluster:
        exchange(state, request)
        return
    import shlex
    request["events"] = inventory(state)
    request["snapshots"] = list(snapshots_for(active))
    program = str(Path(site["shared"]) / ".local/lib/trainctl/bridge.py")
    answer = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                             "-o", "ConnectTimeout=6", alias, shlex.join(["/usr/bin/python3", program])],
                            input=json.dumps(request), text=True, capture_output=True, timeout=90)
    if answer.returncode:
        if not account and "bridge.py" in answer.stderr and "No such file" in answer.stderr:
            # Local-only installations have no shared journal endpoint.
            return
        raise ValueError(answer.stderr.strip()[-450:] or "共享台账同步失败")
    response = json.loads(answer.stdout)
    import_events(state, response["events"])
    import_snapshots(state, response.get("snapshots", []))
    path = state / "linked-videos.json"
    if "videos" in response and read_json(path) != response["videos"]:
        write_json(path, response["videos"])
    path = state / "linked-reports.json"
    if read_json(path) != response["reports"]:
        write_json(path, response["reports"])
    path = state / "external-jobs.json"
    if read_json(path) != response["jobs"]:
        write_json(path, response["jobs"])


if __name__ == "__main__":
    from worker import SHARED, TRAINCTL_SITE
    if TRAINCTL_SITE.get("role") != "shared":
        sys.exit("此入口仅供共享端使用")
    request = json.load(sys.stdin)
    request.update(account=TRAINCTL_SITE.get("slurm_account"), shared=True)
    print(json.dumps(exchange(SHARED / ".local/share/trainctl", request)))
