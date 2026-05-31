"""OpenAI-compatible routing gateway for a local multi-backend LLM stack.

The gateway exposes a single OpenAI-style surface (`/v1/...`) and dispatches
each request to the correct vLLM backend based on the ``model`` alias found in
the request body. It transparently supports both buffered JSON responses and
Server-Sent Events (SSE) streaming, which Continue.dev and Aider rely on for
incremental code generation.

Design goals
------------
* **Modular**: routing config is data, not code. New backends are added by
  editing :class:`Settings` / environment variables.
* **Extensible**: a :class:`MiddlewarePipeline` runs ordered async hooks over
  every request *before* it is forwarded. This is the seam where future
  RAG retrieval or LangGraph orchestration is injected -- no endpoint changes
  required.
* **Type-hinted**: every public surface carries annotations for static
  analysis and editor support.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Final

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "info").upper(),
    format="%(asctime)s %(levelname)s [gateway] %(message)s",
)
logger: Final = logging.getLogger("gateway")

# A type alias describing the OpenAI-style JSON chat payload. We keep it loose
# (``dict``) because the gateway is a transparent proxy and must not drop
# unknown fields that downstream tools or future model versions introduce.
ChatPayload = dict[str, Any]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
class Settings:
    """Runtime configuration sourced from environment variables.

    Kept as a tiny plain class (rather than pydantic-settings) so it has zero
    import-time side effects and is trivial to override in tests.
    """

    def __init__(self) -> None:
        self.host: str = os.getenv("GATEWAY_HOST", "0.0.0.0")
        self.port: int = int(os.getenv("GATEWAY_PORT", "4000"))
        self.upstream_timeout: float = float(os.getenv("UPSTREAM_TIMEOUT", "600"))

        # Model alias -> upstream OpenAI-compatible base URL.
        # This dict is the single source of truth for routing.
        self.routes: dict[str, str] = {
            "qwen3.6": os.getenv("QWEN_BACKEND_URL", "http://vllm-qwen:8000"),
            "deepseek-v2": os.getenv("DEEPSEEK_BACKEND_URL", "http://vllm-deepseek:8001"),
            # 6GB-friendly default backend (see vllm-coder-lite in compose).
            "coder-lite": os.getenv("CODER_LITE_BACKEND_URL", "http://vllm-coder-lite:8002"),
        }


settings: Final = Settings()


# ---------------------------------------------------------------------------
# Middleware pipeline (RAG / LangGraph injection point)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class RequestContext:
    """Mutable context threaded through the middleware pipeline.

    Middleware may freely mutate :attr:`payload` (e.g. inject retrieved
    context into ``messages``) and stash arbitrary data in :attr:`scratch`.
    """

    model_alias: str
    payload: ChatPayload
    scratch: dict[str, Any] = field(default_factory=dict)


# A middleware is any async callable that receives the context and returns it
# (possibly mutated). Returning the context -- rather than mutating in place
# only -- keeps composition explicit and testable.
Middleware = Callable[[RequestContext], Awaitable[RequestContext]]


class MiddlewarePipeline:
    """Ordered, async pre-processing chain applied to every chat request.

    Register RAG retrievers, prompt rewriters, or a LangGraph entrypoint here::

        pipeline.use(my_rag_retriever)
        pipeline.use(my_guardrail_filter)

    Each hook runs in registration order before the request is forwarded.
    """

    def __init__(self) -> None:
        self._hooks: list[Middleware] = []

    def use(self, hook: Middleware) -> Middleware:
        """Register a middleware. Usable as a decorator."""
        self._hooks.append(hook)
        logger.info("registered middleware: %s", getattr(hook, "__name__", repr(hook)))
        return hook

    async def run(self, ctx: RequestContext) -> RequestContext:
        for hook in self._hooks:
            ctx = await hook(ctx)
        return ctx


pipeline: Final = MiddlewarePipeline()


# Example no-op middleware. Replace / extend with real RAG or LangGraph logic.
@pipeline.use
async def passthrough(ctx: RequestContext) -> RequestContext:
    """Default hook: forwards the request unchanged.

    Swap the body of this function (or register additional hooks via
    ``pipeline.use``) to enrich ``ctx.payload['messages']`` with retrieved
    documents or to delegate to a LangGraph runnable.
    """
    return ctx


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
class GatewayError(Exception):
    """Raised when a request cannot be routed to a backend."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class ModelRouter:
    """Resolves a model alias to its upstream base URL."""

    def __init__(self, routes: dict[str, str]) -> None:
        self._routes = routes

    @property
    def aliases(self) -> list[str]:
        return list(self._routes)

    def resolve(self, model_alias: str | None) -> str:
        if not model_alias:
            raise GatewayError(400, "Request body is missing required 'model' field.")
        base_url = self._routes.get(model_alias)
        if base_url is None:
            raise GatewayError(
                404,
                f"Unknown model '{model_alias}'. Known aliases: {self.aliases}.",
            )
        return base_url.rstrip("/")


router: Final = ModelRouter(settings.routes)


# ---------------------------------------------------------------------------
# Lifespan: shared async HTTP client
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Forwarding helpers
# ---------------------------------------------------------------------------
# Hop-by-hop / connection-specific headers that must not be relayed upstream.
_HOP_BY_HOP: Final[frozenset[str]] = frozenset(
    {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "accept-encoding"}
)


def _forward_headers(request: Request) -> dict[str, str]:
    """Filter inbound headers so we can safely re-send them upstream.

    Notably preserves ``Authorization`` so per-tenant API keys pass through.
    """
    return {k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP}


async def _proxy_streaming(
    client: httpx.AsyncClient,
    url: str,
    payload: ChatPayload,
    headers: dict[str, str],
) -> StreamingResponse:
    """Forward an SSE streaming completion, relaying raw event bytes.

    We stream upstream chunks verbatim so OpenAI's ``data: {...}\\n\\n`` event
    framing (and the terminal ``data: [DONE]``) reaches the client untouched --
    exactly what Continue.dev and Aider expect.
    """

    async def event_stream() -> AsyncIterator[bytes]:
        req = client.build_request("POST", url, json=payload, headers=headers)
        resp = await client.send(req, stream=True)
        try:
            if resp.status_code >= 400:
                body = await resp.aread()
                logger.warning("upstream %s returned %s", url, resp.status_code)
                yield body
                return
            async for chunk in resp.aiter_raw():
                yield chunk
        finally:
            await resp.aclose()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _proxy_buffered(
    client: httpx.AsyncClient,
    url: str,
    payload: ChatPayload,
    headers: dict[str, str],
) -> Response:
    """Forward a non-streaming completion and relay the JSON response."""
    upstream = await client.post(url, json=payload, headers=headers)
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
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
    headers = _forward_headers(request)
    client: httpx.AsyncClient = request.app.state.http

    is_streaming = bool(payload.get("stream", False))
    logger.info("route %s -> %s (stream=%s)", model_alias, url, is_streaming)

    try:
        if is_streaming:
            return await _proxy_streaming(client, url, payload, headers)
        return await _proxy_buffered(client, url, payload, headers)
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
