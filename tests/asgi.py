"""Minimal synchronous ASGI client for tests (stdlib only).

Drives the FastAPI app through its real ASGI interface — routing, request
validation, static mounts — without starlette's TestClient (whose HTTP
dependency isn't part of this project's requirements). No lifespan events are
sent, so the scheduler never starts.
"""

from __future__ import annotations

import asyncio
import json as _json
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass
class Response:
    status_code: int
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self):
        return _json.loads(self.body)


class ASGIClient:
    def __init__(self, app):
        self.app = app

    def request(self, method: str, url: str, json=None,
                headers: dict[str, str] | None = None, raw_body: bytes | None = None
                ) -> Response:
        parts = urlsplit(url)
        body = raw_body if raw_body is not None else (
            b"" if json is None else _json.dumps(json).encode())
        extra = {"host": "localhost:8000", **(headers or {})}
        headers = [(k.lower().encode(), v.encode()) for k, v in extra.items()]
        if json is not None:
            headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(body)).encode()))
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": method.upper(), "scheme": "http", "path": parts.path,
            "raw_path": parts.path.encode(), "root_path": "",
            "query_string": parts.query.encode(), "headers": headers,
            "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
        }
        out: dict = {"status": None, "headers": {}, "body": b""}

        async def run():
            messages = [{"type": "http.request", "body": body, "more_body": False}]
            done = asyncio.Event()

            async def receive():
                if messages:
                    return messages.pop(0)
                # like a real client: only "disconnect" once the response is
                # complete (streaming responses watch for early disconnects)
                await done.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if message["type"] == "http.response.start":
                    out["status"] = message["status"]
                    out["headers"] = {k.decode().lower(): v.decode()
                                      for k, v in message.get("headers", [])}
                elif message["type"] == "http.response.body":
                    out["body"] += message.get("body", b"")
                    if not message.get("more_body", False):
                        done.set()

            await self.app(scope, receive, send)
            done.set()

        asyncio.run(run())
        return Response(out["status"], out["headers"], out["body"])

    def get(self, url: str, headers: dict[str, str] | None = None) -> Response:
        return self.request("GET", url, headers=headers)

    def post(self, url: str, json=None, headers: dict[str, str] | None = None) -> Response:
        return self.request("POST", url, json=json, headers=headers)

    def put(self, url: str, json=None, headers: dict[str, str] | None = None) -> Response:
        return self.request("PUT", url, json=json, headers=headers)
