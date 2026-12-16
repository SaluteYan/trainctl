"""Merge event-sourced annotations, evidence and scheduler records without mutating run.json."""
import fcntl
import json
import math
from pathlib import Path
import re
from uuid import uuid4

from datetime import datetime, timezone
from worker import read_json, write_json, in_shared

VERDICTS = ("待验证", "达到预期", "部分达标", "未达预期")
LINKS = ("baseline", "resume", "reference", "evaluation", "video", "diagnosis")
FIELDS = {"title", "situation", "task", "action", "result", "verdict", "notes", "branch",
          "project", "links", "evidence", "targets", "repository", "remote_directory"}
ACTIVE_STATES = {"queued", "running", "unconfirmed"}
LABELS = {"ep_goal_sr_pct": "训练达标率", "ep_drop_pct": "掉落率", "pos_err_m": "位置误差（米）",
          "rot_err_rad": "旋转误差（弧度）", "mean_step_rew": "每步奖励", "fps": "采样速度"}


def validate(fields):
    if not isinstance(fields, dict) or not fields or fields.keys() - FIELDS:
        raise ValueError("修订字段无效")
    for key, value in fields.items():
        if key == "links":
            if not isinstance(value, dict) or value.keys() - set(LINKS):
                raise ValueError("关联类型无效")
            for ids in value.values():
                if not isinstance(ids, list) or not all(isinstance(i, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,140}", i) for i in ids):
                    raise ValueError("关联编号无效")
        elif key == "targets":
            if not isinstance(value, list):
                raise ValueError("量化目标应为列表")
            for target in value:
                if (not isinstance(target, dict) or target.get("metric") not in LABELS
                        or target.get("op") not in (">=", "<=")
                        or type(target.get("value")) not in (int, float) or not math.isfinite(target["value"])):
                    raise ValueError("量化目标必须提供已支持的训练指标、比较符和数值")
        elif not isinstance(value, str) or len(value) > 6000:
            raise ValueError("文字字段最多 6000 字")
    if "verdict" in fields and fields["verdict"] not in VERDICTS:
        raise ValueError("结论无效")
    if "project" in fields and not re.fullmatch("[a-z0-9][a-z0-9_-]{0,79}", fields["project"]):
        raise ValueError("项目编号无效")


def events(state, ident):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,139}", ident):
        raise ValueError("无效编号")
    folder = state / "journal" / ident
    pending = sorted((read_json(p) for p in folder.glob("*.json")), key=lambda e: (e["at"], e["revision"]))
    ordered = []
    while pending:
        remaining = {entry["revision"] for entry in pending}
        ready = [e for e in pending if not remaining.intersection(e["parents"])]
        if not ready:
            raise ValueError("修订记录存在循环")
        ordered.extend(ready)
        pending = [e for e in pending if e not in ready]
    return ordered


def heads(history):
    parents = {p for event in history for p in event["parents"]}
    return sorted(e["revision"] for e in history if e["revision"] not in parents)


def revise(state, ident, fields, author, expected=None):
    validate(fields)
    events(state, ident)
    folder = state / "journal" / ident
    folder.mkdir(parents=True, exist_ok=True, mode=0o770 if in_shared(folder) else 0o700)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = events(state, ident)
        previous = heads(history)
        if expected is not None and expected != previous:
            raise ValueError("此记录已有新版本，请保留当前文字，刷新后合并。")
        event = dict(id=ident, revision=uuid4().hex, at=datetime.now(timezone.utc).isoformat(timespec="microseconds"), author=author, parents=previous, fields=fields)
        write_json(folder / (event["revision"] + ".json"), event)
    return event


def outcome(row):
    state = row["status"]
    if state in ACTIVE_STATES:
        return {"running": "训练进行中，结束后更新结果。", "queued": "等待调度或初始化。",
                "unconfirmed": "提交回执待核对。"}[state], "待验证"
    amounts = row.get("metrics") or {}
    count = row.get("completed_rounds")
    summary = {"completed": "已完成", "interrupted": "已中断", "failed": "执行失败"}.get(state, state)
    if count is not None:
        summary += f"，共 {count} 轮"
    parts = [summary]
    if state != "completed" and row.get("reason"):
        parts.append(row["reason"][:150])
    values = [f"{LABELS[k]} {v:g}" + ("%" if k.endswith("_pct") else "")
              for k, v in amounts.items() if k in LABELS and type(v) in (int, float)]
    if values:
        parts.append("末轮" + "，".join(values[:3]))
    checks = []
    for target in row.get("targets") or []:
        key, op, expected = target["metric"], target["op"], target["value"]
        if type(amounts.get(key)) in (int, float) and math.isfinite(amounts[key]):
            checks.append(amounts[key] >= expected if op == ">=" else amounts[key] <= expected)
    verdict = "待验证"
    if state == "completed" and checks and len(checks) == len(row["targets"]):
        verdict = "达到预期" if all(checks) else "部分达标" if any(checks) else "未达预期"
    return "。".join(parts).rstrip("。") + "。", verdict


def ingest_evaluations(state, record):
    """Read only matched, structured, locally archived evaluation summaries."""
    files = state / "projects" / record["project"] / "runs" / record["id"] / "files"
    evaluations = []
    if not files.is_dir():
        return evaluations
    for path in sorted(files.rglob("*.json")):
        if "eval" not in path.name.lower() and "summary" not in path.name.lower():
            continue
        try:
            if path.is_symlink() or path.stat().st_size > 4 * 1024**2:
                continue
            report = read_json(path)
            if not isinstance(report, dict) or report.get("run_id") != record["id"]:
                continue
            for label, values in report.items():
                if not isinstance(values, dict) or "episode_at_least_1_goal_sr_pct" not in values:
                    continue
                evaluations.append({"source": str(path.relative_to(files)), "label": label,
                                    "rate": values["episode_at_least_1_goal_sr_pct"], "metric": "至少一次达标率",
                                    "n": values.get("num_episodes"), "step": report.get("checkpoint_iteration")})
        except (OSError, ValueError):
            continue
    return evaluations


def combine(state, rows, *, include_videos=True):
    result = []
    reports = read_json(state / "linked-reports.json") or {}
    for raw in rows:
        row = dict(raw)
        history = events(state, row["id"])
        row["history"] = history
        row["heads"] = heads(history)
        row["conflict"] = len(row["heads"]) > 1
        row.setdefault("title", (row.get("purpose") or row["id"])[:42])
        row.setdefault("situation", "背景待补充")
        row.setdefault("task", row.get("purpose") or "目标待补充")
        row.setdefault("action", row.get("changes") or "改动待补充")
        row.setdefault("branch", "")
        row.setdefault("links", {})
        row.setdefault("targets", [])
        row.setdefault("notes", "")
        row.setdefault("evidence", "")
        manual = {}
        for event in history:
            fields = event["fields"]
            if event["author"] == "manual":
                manual.update(fields)
            else:
                row.update(fields)
        row.update(manual)
        row["manual_fields"] = sorted(manual)
        if row.get("external") and row["project"] == "inbox":
            row["situation"] = row.get("situation") or "待核实来源"
        if row.get("assigned_node") not in (None, "", "None", "(null)"):
            row["host"] = row["assigned_node"]
        summary, verdict = outcome(row)
        row["generated_result"] = summary
        row["result"] = row.get("result") or summary
        row.setdefault("verdict", verdict)
        row["evaluations"] = ingest_evaluations(state, raw) if not raw.get("external") else []
        row["reports"] = reports.get(row["id"], [])
        for report in row["reports"]:
            row["evaluations"].extend(report["stats"])
        row["related"] = []
        result.append(row)

    by_id = {row["id"]: row for row in result}
    for row in result:
        for kind, targets in row["links"].items():
            for target in targets:
                parent = by_id.get(target)
                if not parent or parent is row:
                    continue
                if kind == "baseline":
                    row["baseline_summary"] = parent["generated_result"]
                for a, b, reverse in ((row, parent, False), (parent, row, True)):
                    a["related"].append({"id": b["id"], "kind": kind, "reverse": reverse,
                                         "title": b["title"], "job_id": b.get("job_id"),
                                         "project": b["project"], "status": b["status"]})
    for row in result:
        for related in row["related"]:
            if related["reverse"] and related["kind"] in {"evaluation", "video", "diagnosis"}:
                child = by_id[related["id"]]
                related["result"] = child.get("result")
                related["at"] = child.get("actual_ended_at") or child.get("submitted_at")
    if include_videos:
        from videos import attach
        attach(state, result)
    return result


def external_records(state, active, tracked, jobs=None):
    known = {str(r["job_id"]): r for r in tracked if r.get("job_id")}
    if jobs is None:
        jobs = read_json(state / "external-jobs.json") or {}
    profiles = [read_json(p) for p in active.glob("*/project.json")]
    out = []
    for row in jobs.values():
        if str(row["job_id"]) in known:
            continue
        job = dict(row, project="inbox", external=True, parameters={}, gpus=[], links={})
        matches = set()
        for profile in profiles:
            for h in profile["hosts"].values():
                for root in (h["storage"], h["repo"]):
                    if any(str(path).startswith(root.rstrip("/") + "/") or path == root
                           for path in (row.get("cwd"), row.get("stdout"))):
                        matches.add(profile["id"])
        if len(matches) == 1:
            job["project"] = matches.pop()
        name = row["job_name"].lower()
        for kind, pattern in (("evaluation", r"eval|test"), ("video", r"vid|record|render"), ("diagnosis", "diag")):
            if re.search(pattern, name):
                parents = [known[n] for n in re.findall(r"(?<![a-z0-9])\d+(?![a-z0-9])", name) if n in known]
                if len(parents) == 1 and job["project"] in ("inbox", parents[0]["project"]):
                    job.update(project=parents[0]["project"], links={kind: [parents[0]["id"]]})
                break
        out.append(job)
    return out
