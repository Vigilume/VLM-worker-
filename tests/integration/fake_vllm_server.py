"""A tiny OpenAI-compatible fake of the vLLM server (real HTTP over localhost) for integration tests."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional


class FakeVLLMServer:
    """Serves /health and /v1/chat/completions on 127.0.0.1:<random port>.

    * ``fail_next_completions``: return HTTP 503 for the next N completion calls (GPU outage)
    * ``unhealthy_polls``: return 503 on the next N /health calls
    * ``api_key``: when set, require ``Authorization: Bearer <key>`` (401 otherwise)
    """

    def __init__(self, api_key: Optional[str] = None, host: str = "127.0.0.1", port: int = 0) -> None:
        self.api_key = api_key
        self.requests: list[dict] = []
        self.health_calls = 0
        self.fail_next_completions = 0
        self.unhealthy_polls = 0
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output clean
                return

            def _send(self, status: int, body: dict | None = None) -> None:
                payload = json.dumps(body or {}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _authorized(self) -> bool:
                return server.api_key is None or self.headers.get("Authorization") == f"Bearer {server.api_key}"

            def do_GET(self):
                if self.path == "/health":
                    with server._lock:
                        server.health_calls += 1
                        if server.unhealthy_polls > 0:
                            server.unhealthy_polls -= 1
                            return self._send(503)
                    return self._send(200)
                return self._send(404, {"error": "not found"})

            def do_POST(self):
                # Always drain the (multi-MB) request body first; answering before reading it makes
                # Windows reset the socket mid-upload, which the client rightly treats as transient.
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path != "/v1/chat/completions":
                    return self._send(404, {"error": "not found"})
                if not self._authorized():
                    return self._send(401, {"error": "Unauthorized"})
                body = json.loads(raw)
                with server._lock:
                    server.requests.append(body)
                    if server.fail_next_completions > 0:
                        server.fail_next_completions -= 1
                        return self._send(503, {"error": "GPU busy"})
                content = body["messages"][1]["content"]
                if isinstance(content, list):
                    images = sum(1 for part in content if part.get("type") == "image_url")
                    text = f"A person in a red jacket moves across the lobby ({images} frames)."
                    prompt_tokens = 50 + 600 * images
                else:
                    images = 0
                    text = "<think>merge</think>Two people move across the lobby and then separate."
                    prompt_tokens = 120
                return self._send(200, {
                    "id": "cmpl-1", "object": "chat.completion", "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 25, "total_tokens": prompt_tokens + 25},
                })

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://{host}:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeVLLMServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def vision_requests(self) -> list[dict]:
        return [r for r in self.requests if isinstance(r["messages"][1]["content"], list)]

    def text_requests(self) -> list[dict]:
        return [r for r in self.requests if isinstance(r["messages"][1]["content"], str)]
