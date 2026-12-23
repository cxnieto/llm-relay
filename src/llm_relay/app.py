"""The HTTP side: the same addresses as the OpenAI API, plus a panel."""

from __future__ import annotations

import hmac
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from .config import Client, Config
from .relay import Problem, Relay

PANEL = Path(__file__).with_name("panel.html")
MAX_BODY = 10_000_000


def matches(request: Request, key_env: str) -> bool:
    expected = os.environ.get(key_env, "")
    given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    return bool(expected) and hmac.compare_digest(expected.encode(), given.encode())


def create_app(config: Config, relay: Relay | None = None) -> FastAPI:
    relay = relay or Relay(config)

    @asynccontextmanager
    async def life(_: FastAPI):
        yield
        await relay.close()

    app = FastAPI(title="llm-relay", lifespan=life, docs_url=None, redoc_url=None, openapi_url=None)

    def who(request: Request) -> Client:
        for client in config.clients.values():
            if not client.key_env or matches(request, client.key_env):
                return client
        raise Problem(401, "unknown key", "unauthorized")

    @app.exception_handler(Problem)
    async def problem(_: Request, e: Problem) -> JSONResponse:
        headers = {} if e.retry_after is None else {"Retry-After": str(round(e.retry_after))}
        return JSONResponse({"error": {"message": e.message, "type": e.kind}}, e.status, headers)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        client = who(request)
        raw = bytearray()
        async for part in request.stream():
            raw += part
            if len(raw) > MAX_BODY:
                raise Problem(413, "the request is too big", "invalid_request")
        try:
            body = json.loads(raw)
        except ValueError as e:
            raise Problem(400, "the body is not JSON", "invalid_request") from e
        if isinstance(body, dict) and body.get("stream"):
            pieces, call = await relay.stream(client, body)
            headers = call.headers | {"cache-control": "no-store"}
            headers.pop("x-relay-cost-usd")
            return StreamingResponse(pieces, media_type="text/event-stream", headers=headers)
        answer, call = await relay.complete(client, body)
        return JSONResponse(answer, headers=call.headers)

    @app.get("/v1/models")
    async def models(request: Request) -> dict:
        who(request)
        return {"object": "list", "data": [{"id": r, "object": "model", "owned_by": "relay"} for r in config.routes]}

    @app.get("/health")
    async def health() -> dict:
        return {"targets": {name: b.state for name, b in relay.breakers.items()}}

    @app.get("/api/stats")
    async def stats(request: Request, hours: float = 24) -> dict:
        if config.admin_key_env and not matches(request, config.admin_key_env):
            raise Problem(401, "the panel needs the admin key", "unauthorized")
        clients = [
            {"name": c.name, "usd": relay.store.spent(c.name) / 1e9, "limit": c.daily_nanos and c.daily_nanos / 1e9}
            for c in config.clients.values()
        ]
        states = {name: b.state for name, b in relay.breakers.items()}
        return relay.store.stats(min(max(hours, 0.01), 720)) | {"clients": clients, "states": states}

    @app.get("/")
    async def panel() -> HTMLResponse:
        return HTMLResponse(PANEL.read_text("utf-8"))

    return app
