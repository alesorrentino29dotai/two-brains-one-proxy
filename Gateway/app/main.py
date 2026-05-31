"""FastAPI application wiring for the DeepTech LLM Gateway.

Exposes a single OpenAI-style surface (``/v1/...``) and dispatches each request
to the correct vLLM backend based on the ``model`` alias in the request body.
Supports both buffered JSON responses and SSE streaming (required by
Continue.dev and Aider for incremental code generation).

Run locally with::

    uvicorn app.main:app --host 0.0.0.0 --port 4000
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import settings
from .middleware import ChatPayload, RequestContext, pipeline
from .proxy import forward_headers, proxy_buffered, proxy_streaming
from .routing import GatewayError, ModelRouter

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "info").upper(),
    format="%(asctime)s %(levelname)s [gateway] %(message)s",
)
logger: Final = logging.getLogger("gateway")

router: Final = ModelRouter(settings.routes)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create one pooled :class:`httpx.AsyncClient` for the app's lifetime."""
    timeout = httpx.Timeout(settings.upstream_timeout, connect=10.0)
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=20)
    app.state.http = httpx.AsyncClient(timeout=timeout, limits=limits)
    logger.info("gateway ready; routes=%s", settings.routes)
    try:
        yield
    finally:
        await app.state.http.aclose()


app: Final = FastAPI(
    title="DeepTech LLM Gateway",
    version="1.0.0",
    summary="OpenAI-compatible router across local vLLM MoE backends.",
    lifespan=lifespan,
)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    """OpenAI-compatible chat endpoint with backend routing + SSE support."""
    try:
        payload: ChatPayload = await request.json()
    except Exception:  # noqa: BLE001 - any malformed body is a client error.
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    try:
        model_alias = payload.get("model")
        base_url = router.resolve(model_alias)
    except GatewayError as exc:
        return JSONResponse({"error": exc.message}, status_code=exc.status_code)

    # Run the (future RAG / LangGraph) middleware pipeline before forwarding.
    ctx = await pipeline.run(RequestContext(model_alias=str(model_alias), payload=payload))
    payload = ctx.payload

    url = f"{base_url}/v1/chat/completions"
    headers = forward_headers(request)
    client: httpx.AsyncClient = request.app.state.http

    is_streaming = bool(payload.get("stream", False))
    logger.info("route %s -> %s (stream=%s)", model_alias, url, is_streaming)

    try:
        if is_streaming:
            return await proxy_streaming(client, url, payload, headers)
        return await proxy_buffered(client, url, payload, headers)
    except httpx.HTTPError as exc:
        logger.error("upstream error talking to %s: %s", url, exc)
        return JSONResponse(
            {"error": f"Upstream backend unavailable: {exc}"}, status_code=502
        )


class ModelCard(BaseModel):
    """Minimal OpenAI ``/v1/models`` entry."""

    id: str
    object: str = "model"
    owned_by: str = "deeptech-gateway"


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelCard] = Field(default_factory=list)


@app.get("/v1/models", response_model=ModelList)
async def list_models() -> ModelList:
    """Advertise routable aliases so clients can auto-discover models."""
    return ModelList(data=[ModelCard(id=alias) for alias in router.aliases])


@app.get("/healthz")
async def healthz() -> dict[str, object]:
    """Liveness probe used by Docker/Kubernetes."""
    return {"status": "ok", "routes": router.aliases}


def run() -> None:
    """Console entrypoint: start uvicorn from settings."""
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    run()
