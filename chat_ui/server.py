"""Standalone Chat-only UI server (separate port, does not modify existing frontend).

Usage:
    python chat_ui/server.py
    python chat_ui/server.py --port 8030 --api-base http://127.0.0.1:8020
"""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent
INDEX_HTML = ROOT_DIR / "index.html"
API_ROUTES = {
    "/api/chat": "/v1/chat/agentic",
    "/api/ocr": "/v1/chat/ocr",
    "/api/vlm": "/v1/chat/vlm",
}


def _detect_api_base(explicit: str | None) -> str:
    if explicit:
        return explicit.rstrip("/")
    env_url = os.environ.get("CHAT_UI_API_BASE", "").strip()
    if env_url:
        return env_url.rstrip("/")
    for port in (8020, 8000):
        candidate = f"http://127.0.0.1:{port}"
        try:
            r = httpx.get(f"{candidate}/health/ready", timeout=1.5)
            if r.status_code == 200:
                return candidate
        except Exception:
            continue
    return "http://127.0.0.1:8020"


def make_handler(api_base: str, client: httpx.Client):
    class ChatUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            print(f"[chat_ui] {self.address_string()} - {format % args}", flush=True)

        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = INDEX_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/health":
                try:
                    resp = client.get(f"{api_base}/health/ready", timeout=5.0)
                    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                    self._send_json(resp.status_code, {**data, "api_base": api_base})
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.BAD_GATEWAY,
                        {"status": "offline", "api_base": api_base, "detail": str(exc)},
                    )
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def do_POST(self) -> None:
            route = API_ROUTES.get(self.path)
            if route is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            if self.path in {"/api/ocr", "/api/vlm"} and length > 7_200_000:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"detail": "Ảnh quá lớn."})
                return
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                resp = client.post(
                    f"{api_base}{route}",
                    content=raw_body,
                    headers={"Content-Type": "application/json"},
                    timeout=180.0,
                )
                out = resp.content
                self.send_response(resp.status_code)
                self.send_header("Content-Type", resp.headers.get("content-type", "application/json; charset=utf-8"))
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_GATEWAY,
                    {"detail": f"Không kết nối được backend ({api_base}): {exc}"},
                )

    return ChatUIHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone AI4Industry Chat UI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=9012, help="Bind port (default: 9012)")
    parser.add_argument("--api-base", default=None, help="Backend API base URL (default: auto-detect 8020/8000)")
    args = parser.parse_args()

    api_base = _detect_api_base(args.api_base)
    with httpx.Client() as client:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(api_base, client))
        print(f"AI4Industry Chat UI running at http://{args.host}:{args.port} -> backend {api_base}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
