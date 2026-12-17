"""The ranged download sends the access token to the first host only, also when that host redirects to another one."""

import functools
import importlib.util
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

requests = pytest.importorskip("requests")
SCRIPT = pathlib.Path(__file__).parents[2] / "data/stages/02_midtrain1/scripts/download_pinned.py"
BODY = b"one\ntwo\nthree\npart of a li"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.seen.append((self.path, self.headers.get("Authorization"), self.headers.get("Range")))
        if self.path.startswith("/datasets/"):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/file")
            self.end_headers()
            return
        self.send_response(206)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY)

    def log_message(self, *args):
        pass


def test_token_stays_on_the_first_host(tmp_path, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.seen = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    spec = importlib.util.spec_from_file_location("download_pinned", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    monkeypatch.setenv("NO_PROXY", "*")
    get = requests.get
    local = f"http://localhost:{server.server_port}"
    monkeypatch.setattr(requests, "get", functools.wraps(get)(lambda url, **kw: get(url.replace("https://huggingface.co", local), **kw)))
    out = tmp_path / "sub" / "file.jsonl"
    try:
        module.ranged("some/repo", "rev", "file.jsonl", len(BODY), str(out))
    finally:
        server.shutdown()
        server.server_close()
    assert [(p, a) for p, a, _ in server.seen] == [("/datasets/some/repo/resolve/rev/file.jsonl", "Bearer secret-token"), ("/file", None)]
    assert {r for _, _, r in server.seen} == {f"bytes=0-{len(BODY) - 1}"}
    assert out.read_bytes() == b"one\ntwo\nthree\n"
