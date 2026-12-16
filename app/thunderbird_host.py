#!/usr/bin/python3
"""Deliver trainctl confirmation and result notifications through Thunderbird."""

from datetime import datetime, timedelta, timezone
import fcntl
import json
import struct
import sys
from uuid import uuid4
from zoneinfo import ZoneInfo

from mail_notify import build_message, eligible, settings
from trainctl import CONFIG, PLANS, RUN_ID, STATE, archive_path, confirmation_deadline, records
from worker import read_json, write_json


def utc_now():
    return datetime.now(timezone.utc)


def queue_test(config):
    if not config or config.get("transport") != "thunderbird":
        raise ValueError("测试发信需要 Thunderbird 通道")
    now = utc_now()
    ident = "test-" + now.strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    folder = STATE / "thunderbird-mail-tests" / ident
    folder.mkdir(mode=0o700, parents=True)
    write_json(folder / "test.json", {
        "id": ident, "test_mail": True, "recipient": config["recipient"],
        "sender": config["sender"],
    })
    return {"id": ident, "status": "queued", "recipient": config["recipient"]}


def awaiting_confirmation(plan, now):
    return (plan and plan.get("confirmation_mail") and not plan["submitted"]
            and not plan.get("rejected") and now <= confirmation_deadline(plan["spec"]))


def confirmation_jobs(only_pending=False):
    now = utc_now()
    for path in sorted(PLANS.glob("*.json")):
        if not RUN_ID.fullmatch(path.stem):
            continue
        plan = read_json(path)
        if not plan or not plan.get("confirmation_mail"):
            continue
        if only_pending and not awaiting_confirmation(plan, now):
            continue
        yield {"id": "confirmation-" + path.stem, "confirmation_plan": plan["spec"], "plan_path": path}


def confirmation_counts():
    counts = {"pending": 0, "sent": 0}
    for item in confirmation_jobs():
        marker = read_json(delivery_folder(item) / "gmail-delivery.json") or {}
        if marker.get("status") == "sent":
            counts["sent"] += 1
        elif awaiting_confirmation(read_json(item["plan_path"]), utc_now()):
            counts["pending"] += 1
    return counts


def confirmation_message(spec):
    output = [f"项目  {spec['project']}", f"方案编号  {spec['id']}",
              f"服务器  {spec['host']}",
              "GPU  " + "、".join(str(gpu["index"]) for gpu in spec["gpus"]),
              f"Git  {spec['commit']}"]
    if spec.get("branch"):
        output.append(f"分支  {spec['branch']}")
    if spec.get("task"):
        output.append(f"目标  {spec['task']}")
    if spec.get("slurm"):
        r, a = spec["slurm"], spec["allocation"]
        if r["node"]=="auto":
            output[2]="提交入口  "+spec["ssh"]+"（Slurm 自动分配）"
            output[3]="候选节点与 GPU  "+"、".join(n+" / "+r["eligible"][n]["model"] for n in a["targets"])
        mem_text = "auto（由集群弹性分配）" if r.get("mem_gib") in (None, "auto") else f"{r['mem_gib']} GiB"
        output.extend([f"{r['node']} · {spec['gpus'][0]['model']} · {r['vram_gib']} GiB · {a['gres']}",
                       f"{r['type']} · {r['compute']} · MPS {a['mps']} · CPU {r['cpus']} · RAM {mem_text} · {r['time']}"])
    labels = {"iterations": "训练轮数", "num_envs": "并行环境数",
              "minibatch_size": "minibatch 大小", "mini_epochs": "每轮 epoch 数",
              "horizon_length": "每轮每环境采样步数", "seed": "seed"}
    if spec.get("adapter")=="dexflex_v4":
        labels={**{f"stage{i}_steps":f"阶段 {i} 更新次数" for i in range(1,5)},"motion_label":"标签"}
    output.extend(f"{label}  {spec['parameters'][key]}" for key, label in labels.items()
                  if key in spec["parameters"])
    if spec.get("purpose"):
        output.append(f"训练目的  {spec['purpose']}")
    deadline = confirmation_deadline(spec).astimezone(ZoneInfo("Asia/Shanghai"))
    output.extend((f"有效期至  {deadline:%Y-%m-%d %H:%M:%S}（北京时间）",
                   "", "请返回发起训练的对话（Antigravity / Codex），确认此方案后再启动。"))
    return f"[Trainctl] 待确认训练 · {spec['project']} · {spec['id']}", "\n".join(output) + "\n"


def queued(config, for_claim=False):
    yield from confirmation_jobs(only_pending=for_claim)
    tests = (read_json(path) for path in sorted((STATE / "thunderbird-mail-tests").glob("*/test.json")))
    yield from (row for row in tests if row and row["recipient"] == config["recipient"]
                and row["sender"] == config["sender"])
    yield from sorted((record for record in records() if not record.get("external") and not record.get("mirrored") and eligible(record, config)),
                      key=lambda record: record["id"])


def delivery_folder(record):
    if record.get("test_mail"):
        return STATE / "thunderbird-mail-tests" / record["id"]
    if "confirmation_plan" in record:
        return STATE / "confirmation-mail" / record["confirmation_plan"]["id"]
    return archive_path(record)


def claim(config):
    for record in queued(config, for_claim=True):
        folder = delivery_folder(record)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        marker_path = folder / "gmail-delivery.json"
        with (folder / ".gmail-delivery.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            plan_path = record.get("plan_path")
            if plan_path is not None and not awaiting_confirmation(read_json(plan_path), utc_now()):
                continue
            marker = read_json(marker_path) or {}
            now = utc_now()
            retry_at = marker.get("retry_at")
            if marker.get("status") == "sent" or (retry_at and datetime.fromisoformat(retry_at) > now):
                continue
            if record.get("test_mail"):
                subject = "[Trainctl] Thunderbird 邮件测试"
                body = ("这是一封训练邮件通知测试，由 Thunderbird 使用已登录的 Gmail 账号发送。\n"
                        f"测试编号  {record['id']}\n")
            elif "confirmation_plan" in record:
                subject, body = confirmation_message(record["confirmation_plan"])
            else:
                message = build_message(record, config["recipient"], config["sender"])
                subject = str(message["Subject"])
                body = message.get_content()
            token = uuid4().hex
            write_json(marker_path, {
                "status": "sending", "token": token, "retry_at": (now + timedelta(minutes=15)).isoformat(),
            })
            return {"id": record["id"], "token": token, "to": config["recipient"],
                    "subject": subject, "body": body}
    return None


def settle(config, request):
    record = next((item for item in queued(config) if item["id"] == request.get("id")), None)
    if record is None:
        raise ValueError("Unknown training record")
    folder = delivery_folder(record)
    marker_path = folder / "gmail-delivery.json"
    with (folder / ".gmail-delivery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = read_json(marker_path) or {}
        if marker.get("token") != request.get("token") or not marker.get("token"):
            raise ValueError("Delivery belongs to another attempt")
        if marker["status"] != "sending":
            return {"status": marker["status"]}
        now = utc_now()
        if request.get("sent") is True:
            result = {"status": "sent", "token": marker["token"], "sent_at": now.isoformat(),
                      "message_id": str(request.get("message_id") or "")[:500],
                      "recipient": config["recipient"], "transport": "thunderbird"}
        elif request.get("sent") is False:
            result = {"status": "retry", "token": marker["token"], "error": "Thunderbird send failed",
                      "retry_at": (now + timedelta(minutes=5)).isoformat()}
        else:
            raise ValueError("Delivery result is missing")
        write_json(marker_path, result)
    return {"status": result["status"]}


def handle(request):
    config = settings(CONFIG.parent)
    if not config or config.get("transport") != "thunderbird":
        return {"enabled": False}
    operation = request.get("operation")
    if operation == "settings":
        return {"enabled": True, "sender": config["sender"]}
    if request.get("identity") != config["sender"]:
        if operation != "check" or request.get("identity") is not None:
            raise ValueError("Unconfigured Thunderbird identity")
    if operation == "check":
        STATE.mkdir(parents=True, exist_ok=True)
        write_json(STATE / "thunderbird-mail-status.json", {
            "checked_at": utc_now().isoformat(), "sender_identity_found": request.get("identity") is not None,
        })
        return {"mail": claim(config) if request.get("identity") is not None else None}
    if operation == "settle":
        return settle(config, request)
    raise ValueError("Unknown Thunderbird operation")


def main():
    stdin = sys.stdin.buffer
    header = stdin.read(4)
    if len(header) != 4:
        return
    size, = struct.unpack("=I", header)
    if not 0 < size <= 16 * 1024:
        return
    try:
        request = json.loads(stdin.read(size))
        if not isinstance(request, dict):
            raise ValueError("Expected an object")
        result = handle(request)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Trainctl Thunderbird: {type(exc).__name__}", file=sys.stderr)
        result = {"error": type(exc).__name__}
    data = json.dumps(result, ensure_ascii=False).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("=I", len(data)) + data)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
