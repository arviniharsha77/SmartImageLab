import json
import pathlib
import sys
from http.server import BaseHTTPRequestHandler

BACKEND = pathlib.Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from server import calculate


class handler(BaseHTTPRequestHandler):
    def _reply(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n < 4_500_000:
                raise ValueError("Request exceeds 4.5 MB limit; use a smaller image.")
            req = json.loads(self.rfile.read(n))
            payload = json.dumps(calculate(req), allow_nan=False).encode("utf-8")
            self._reply(200, payload)
        except Exception as e:
            self._reply(400, json.dumps({"error": str(e)}).encode("utf-8"))
