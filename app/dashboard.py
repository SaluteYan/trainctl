"""Per-user loopback dashboard. No shell, submission or cancellation routes."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
from urllib.parse import unquote, urlsplit

from journal import revise

HOST = "127.0.0.1"
PORT = int(os.environ.get("TRAINCTL_PORT", "18763"))
ORIGIN = f"http://{HOST}:{PORT}"
TOKEN = secrets.token_urlsafe(32)


class Handler(BaseHTTPRequestHandler):
    def send_headers(self, status, mime, length, content_range=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        if mime.startswith("video/"):
            self.send_header("Accept-Ranges", "bytes")
        if content_range:
            self.send_header("Content-Range", content_range)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        policy = "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        if mime.startswith("text/html"):
            policy += "; script-src 'unsafe-inline'; connect-src 'self'; img-src 'self'; media-src 'self'"
        self.send_header("Content-Security-Policy", policy)
        self.end_headers()

    def respond(self, value, status=200, mime="application/json"):
        data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        self.send_headers(status, mime, len(data))
        self.wfile.write(data)

    def allowed(self):
        return (self.headers.get("Host") == f"{HOST}:{PORT}" and
                self.headers.get("Origin", ORIGIN) == ORIGIN)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        from trainctl import STATE
        relative = unquote(urlsplit(self.path).path[1:]) or "overview-all.html"
        destination = (STATE / relative).resolve()
        if STATE not in destination.parents or not destination.is_file():
            return self.send_error(404)
        if re.fullmatch(r"overview-[a-z0-9_-]+\.html", relative):
            page = destination.read_text().replace("<!--EDIT_TOKEN-->", TOKEN)
            return self.respond(page.encode(), mime="text/html; charset=utf-8")
        if not re.fullmatch(r"projects/[a-z0-9_-]+/runs/[a-zA-Z0-9_.-]+/(run\.json|summary\.md|curves\.svg|files/.+)", relative):
            return self.send_error(404)
        if ".." in Path(relative).parts or destination != STATE / relative:
            return self.send_error(403)
        mime = mimetypes.guess_type(destination.name)[0]
        if mime not in {"image/png", "image/jpeg", "video/mp4", "video/webm", "application/json", "image/svg+xml"}:
            mime = "text/plain; charset=utf-8" if destination.suffix in {".log",".md",".txt",".csv",".jsonl"} else "application/octet-stream"
        with destination.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            requested = self.headers.get("Range")
            if mime.startswith("video/") and requested:
                # HTML video players seek using a single HTTP byte range.
                match = re.fullmatch(r"bytes=([0-9]{0,19})-([0-9]{0,19})", requested)
                if not match or not any(match.groups()):
                    return self.send_headers(416, mime, 0, f"bytes */{size}")
                left, right = match.groups()
                start = int(left) if left else max(0, size - int(right))
                end = min(size - 1, int(right)) if left and right else size - 1
                if start > end:
                    return self.send_headers(416, mime, 0, f"bytes */{size}")
                remaining = end - start + 1
                self.send_headers(206, mime, remaining, f"bytes {start}-{end}/{size}")
                file.seek(start)
                while remaining:
                    block = file.read(min(remaining, 256 * 1024))
                    if not block:
                        break
                    try:
                        self.wfile.write(block)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    remaining -= len(block)
                return
            self.send_headers(200, mime, size)
            shutil.copyfileobj(file, self.wfile)

    def do_POST(self):
        from trainctl import STATE, check_edit, records, refresh_overview
        if (not self.allowed() or self.headers.get("Origin") != ORIGIN or self.path not in ("/notes", "/video")
                or self.headers.get("X-Trainctl") != TOKEN or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("提交内容过长或为空")
            body = json.loads(self.rfile.read(size))
            row = next((r for r in records() if r["id"] == body["id"]), None)
            if row is None:
                raise ValueError("找不到对应实验")
            if self.path == "/video":
                from trainctl import fetch_video
                target = fetch_video(row, body["name"])
                return self.respond({"location": target.relative_to(STATE).as_posix()})
            if not isinstance(body["heads"], list):
                raise ValueError("请刷新页面再编辑")
            check_edit(row, body["fields"])
            event = revise(STATE, row["id"], body["fields"], "manual", body["heads"])
            refresh_overview()
            self.respond({"saved": event["revision"]})
        except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            self.respond({"error": str(exc)}, 409)


def serve():
    from trainctl import ON_CLUSTER, refresh_overview
    if ON_CLUSTER:
        raise ValueError("编辑页面仅在本机启动")
    refresh_overview()
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        print(ORIGIN, flush=True)
        server.serve_forever()
