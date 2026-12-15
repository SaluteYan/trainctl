"""Local Gmail delivery of terminal trainctl records."""

from datetime import datetime, timedelta, timezone
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import format_datetime
import fcntl
import getpass
import re
import smtplib
import ssl
import sys
import warnings
from zoneinfo import ZoneInfo

from worker import read_json, write_json


TERMINAL = {"completed": "训练完成", "failed": "训练失败", "interrupted": "训练中断"}
METRICS = {
    "ep_goal_sr_pct": "训练达标率（%）",
    "ep_drop_pct": "掉落率（%）",
    "pos_err_m": "位置误差（m）",
    "rot_err_rad": "旋转误差（rad）",
    "mean_step_rew": "每步奖励",
    "fps": "采样速度",
}


def settings(config_dir):
    return read_json(config_dir / "gmail-notifications.json")


def credentials(config_dir):
    path = config_dir / "gmail-credentials.json"
    if not path.is_file():
        return None
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError(f"Gmail 凭据文件权限必须为 0600：{path}")
    return read_json(path)


def event_time(record):
    timestamp = record.get("actual_ended_at") or record.get("observed_at")
    return datetime.fromisoformat(timestamp) if timestamp else None


def eligible(record, config):
    ended = event_time(record)
    return (record["status"] in TERMINAL and ended is not None
            and ended >= datetime.fromisoformat(config["notify_since"]))


def build_message(record, recipient, sender):
    status = TERMINAL[record["status"]]
    message = EmailMessage()
    message["To"] = Address(addr_spec=recipient)
    message["From"] = Address(display_name="Trainctl", addr_spec=sender)
    message["Subject"] = f"[{record['project']}] {status} · {record['id']}"
    message["Date"] = format_datetime(datetime.now(timezone.utc))
    message["Message-ID"] = f"<trainctl.{record['id']}@{message['From'].addresses[0].domain}>"
    code = record.get("exit_code")
    rounds = record.get("completed_rounds")
    planned = (record.get("parameters") or {}).get("iterations")
    gpus = "、".join(str(gpu["index"]) for gpu in record.get("gpus") or [])
    ended = event_time(record).astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    time_label = "结束时间" if record.get("actual_ended_at") else "中断发现时间"
    lines = [status, f"项目  {record['project']}", f"编号  {record['id']}",
             f"{time_label}  {ended}（北京时间）", f"服务器  {record.get('host') or '未记录'}"]
    if record.get("job_id"):
        lines.append(f"Slurm JobID  {record['job_id']}")
    if gpus:
        lines.append(f"GPU  {gpus}")
    if rounds is not None:
        progress = str(rounds) if planned is None else f"{rounds} / {planned}"
        lines.append(f"已完成轮数  {progress}")
    if code is not None and code != 0:
        lines.append(f"退出码  {code}")
    if record.get("purpose"):
        lines.append(f"训练目的  {record['purpose']}")
    selected = [(METRICS[key], value) for key, value in (record.get("metrics") or {}).items()
                if key in METRICS][:3]
    for label, value in selected:
        lines.append(f"{label}  {value:g}")
    lines.extend(("", "可在本机训练总览按编号查看完整摘要、日志位置和图表。"))
    message.set_content("\n".join(lines))
    return message


def gmail(credential, message=None):
    client = smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=8, context=ssl.create_default_context())
    try:
        client.login(credential["sender"], credential["app_password"])
        if message is not None:
            client.send_message(message)
    finally:
        client.close()


def mail_error(exc):
    if isinstance(exc, smtplib.SMTPResponseException):
        return f"{type(exc).__name__} ({exc.smtp_code})"
    return type(exc).__name__


def configure(config_dir, sender):
    if settings(config_dir) is None:
        raise ValueError("邮件通知收件地址尚未配置")
    if not sys.stdin.isatty():
        raise ValueError("请在本机交互式终端输入 Gmail 发件地址和应用专用密码")
    if sender is None:
        try:
            sender = input("Gmail 发件地址: ").strip()
        except EOFError as exc:
            raise ValueError("未输入 Gmail 发件地址") from exc
    name = Address(addr_spec=sender)
    if not name.username or not name.domain or name.addr_spec != sender:
        raise ValueError("请输入完整的 Gmail 发件地址")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            password = "".join(getpass.getpass("Gmail 应用专用密码（输入不回显）: ").split())
        except (getpass.GetPassWarning, EOFError) as exc:
            raise ValueError("无法安全读取 Gmail 应用专用密码") from exc
    if not re.fullmatch(r"[A-Za-z0-9]{16}", password):
        raise ValueError("请输入 Google 生成的 16 位应用专用密码")
    data = {"sender": sender, "app_password": password}
    try:
        gmail(data)
    except OSError as exc:
        raise ValueError(f"Gmail 登录失败：{mail_error(exc)}") from exc
    write_json(config_dir / "gmail-credentials.json", data)
    return {"authenticated": True, "sender": sender}


def deliver(folder, record, config, credential):
    marker = folder / "gmail-delivery.json"
    with (folder / ".gmail-delivery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = read_json(marker) or {}
        if previous.get("status") == "sent":
            return
        now = datetime.now(timezone.utc)
        retry_at = previous.get("retry_at")
        if retry_at and now < datetime.fromisoformat(retry_at):
            return
        message = build_message(record, config["recipient"], credential["sender"])
        try:
            gmail(credential, message)
        except OSError as exc:
            write_json(marker, {"status": "retry", "error": mail_error(exc),
                               "retry_at": (now + timedelta(minutes=5)).isoformat()})
            raise ValueError(f"Gmail 发送失败，将重试：{mail_error(exc)}") from exc
        write_json(marker, {"status": "sent", "sent_at": datetime.now(timezone.utc).isoformat(),
                           "message_id": message["Message-ID"], "recipient": config["recipient"]})
