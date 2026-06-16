"""Minimal web console for Pico Harness."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .models import BackendError
from .service import AppService, ServiceConfig


def serve_web_console(
    *,
    host: str,
    port: int,
    workspace_root: Path,
    memory_path: Path,
    cache_path: Path,
) -> int:
    service = AppService(ServiceConfig(workspace_root=workspace_root, memory_path=memory_path, cache_path=cache_path))
    handler = build_handler(service)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Pico Harness console running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - manual stop
        pass
    finally:
        server.server_close()
    return 0


def build_handler(service: AppService):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_asset("index.html", "text/html; charset=utf-8")
                return
            if parsed.path == "/app.css":
                self._send_asset("app.css", "text/css; charset=utf-8")
                return
            if parsed.path == "/app.js":
                self._send_asset("app.js", "application/javascript; charset=utf-8")
                return
            if parsed.path == "/api/state":
                self._send_json(service.status())
                return
            if parsed.path == "/api/memory":
                params = parse_qs(parsed.query)
                query = params.get("query", [""])[0]
                limit = int(params.get("limit", ["8"])[0])
                self._send_json({"items": service.recall_memory(query=query, limit=limit)})
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            payload = self._read_json()
            try:
                if parsed.path == "/api/run":
                    result = service.run_prompt(
                        prompt=str(payload.get("prompt", "")),
                        backend=str(payload.get("backend", "echo")),
                        model=payload.get("model") or None,
                        runtime=str(payload.get("runtime", "writable")),
                    )
                    self._send_json(result)
                    return
                if parsed.path == "/api/bench":
                    self._send_json(service.run_benchmark())
                    return
                if parsed.path == "/api/memory":
                    item = service.add_memory(
                        text=str(payload.get("text", "")),
                        scope=str(payload.get("scope", "session")),
                        tags=list(payload.get("tags", [])),
                    )
                    self._send_json(item, status=HTTPStatus.CREATED)
                    return
            except (BackendError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length == 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw else {}

        def _send_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_asset(self, name: str, content_type: str) -> None:
            asset = files("pico_harness.static").joinpath(name).read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(asset)))
            self.end_headers()
            self.wfile.write(asset)

    return Handler

