"""Exercise the local editor without an installed profile or a live scheduler."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import dashboard
import trainctl
from worker import write_json, read_json


class EditorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        active = root / "projects"
        self.original = active / "sample/runs/run-a/run.json"
        self.original.parent.mkdir(parents=True)
        write_json(active / "sample/project.json", {"id": "sample"})
        write_json(self.original, dict(id="run-a", project="sample", status="completed", commit="abc"))
        server = dashboard.ThreadingHTTPServer(("127.0.0.1", 0), dashboard.Handler)
        self.addCleanup(server.server_close)
        self.origin = "http://127.0.0.1:" + str(server.server_port)
        for context in (patch.multiple(trainctl, STATE=root, ACTIVE=active),
                        patch.object(dashboard, "ORIGIN", self.origin),
                        patch.object(dashboard, "PORT", server.server_port),
                        patch.object(dashboard.Handler, "log_message")):
            context.start()
            self.addCleanup(context.stop)
        trainctl.refresh_overview()
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.shutdown)
        self.client = build_opener(ProxyHandler({}))

    def edit(self, fields, origin=None):
        payload = json.dumps(dict(id="run-a", heads=[], fields=fields)).encode()
        headers = {"Content-Type": "application/json", "Origin": origin or self.origin,
                   "X-Trainctl": dashboard.TOKEN}
        request = Request(self.origin + "/notes", payload, headers)
        try:
            with self.client.open(request, timeout=4) as response:
                return response.status
        except HTTPError as error:
            error.close()
            return error.code

    def test_edit_and_stale_revision(self):
        self.assertEqual(self.edit({"title": "first"}), 200)
        self.assertEqual(self.edit({"title": "stale"}), 409)
        self.assertEqual(trainctl.records()[0]["title"], "first")
        self.assertNotIn("title", read_json(self.original))

    def test_origins_protected_fields_and_private_files(self):
        self.assertEqual(self.edit({"notes": "unsafe"}, "https://example.invalid"), 403)
        self.assertEqual(self.edit({"commit": "changed"}), 409)
        self.assertEqual(self.edit({"branch": "changed"}), 409)
        with self.assertRaises(HTTPError) as error:
            self.client.open(self.origin + "/projects/sample/project.json", timeout=4)
        self.assertEqual(error.exception.code, 404)
        error.exception.close()
        with self.client.open(self.origin + "/", timeout=4) as response:
            self.assertIn(dashboard.TOKEN, response.read().decode())

    def test_video_range_and_unknown_video(self):
        video = self.original.parent / "files" / "demo.mp4"
        video.parent.mkdir()
        video.write_bytes(b"01234567")
        url = self.origin + "/projects/sample/runs/run-a/files/demo.mp4"
        with self.client.open(Request(url, headers={"Range": "bytes=1-3"}), timeout=4) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.headers["Content-Range"], "bytes 1-3/8")
            self.assertEqual(response.read(), b"123")
        with self.assertRaises(HTTPError) as error:
            self.client.open(Request(url, headers={"Range": "bytes=8-"}), timeout=4)
        self.assertEqual(error.exception.code, 416)
        error.exception.close()
        req = Request(self.origin + "/video", json.dumps(dict(id="run-a", name="../other.mp4")).encode(),
                      headers={"Content-Type": "application/json", "Origin": self.origin,
                               "X-Trainctl": dashboard.TOKEN})
        with self.assertRaises(HTTPError) as error:
            self.client.open(req, timeout=4)
        self.assertEqual(error.exception.code, 409)
        error.exception.close()
