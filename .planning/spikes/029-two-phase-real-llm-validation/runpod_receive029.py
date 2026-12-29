"""
Spike 029 evaluation 2: accept one upload of the stage-1 sample on the pod, then exit.

    UPLOAD_TOKEN=... UPLOAD_SHA256=... python runpod_receive029.py /workspace/029/stage1_sample.jsonl

Only PUT /<UPLOAD_TOKEN> is served and only a gzip with the expected sha256 is kept, so the
licensed prompts never pass through this public repository.
"""
import gzip
import hashlib
import hmac
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

OUT, TOKEN, SHA = Path(sys.argv[1]), os.environ["UPLOAD_TOKEN"], os.environ["UPLOAD_SHA256"]
MAX_BYTES = 20_000_000


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code, text):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(text.encode() + b"\n")

    def do_PUT(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not hmac.compare_digest(self.path, "/" + TOKEN) or not 0 < n <= MAX_BYTES:
            return self._reply(404, "no")
        body = self.rfile.read(n)
        if hashlib.sha256(body).hexdigest() != SHA:
            return self._reply(400, "sha256 mismatch")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_bytes(gzip.decompress(body))
        self._reply(200, "ok")
        self.server.done = True

    def log_message(self, *a):
        pass


srv = HTTPServer(("0.0.0.0", 8000), Handler)
srv.done = False
while not srv.done:
    srv.handle_request()
print("P029 sample received", flush=True)
