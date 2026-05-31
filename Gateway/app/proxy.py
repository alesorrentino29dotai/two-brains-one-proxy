"""Upstream forwarding helpers.

Encapsulates the two ways the gateway relays a chat completion to a backend:
buffered (single JSON response) and streaming (raw SSE byte relay). Keeping
these here separates I/O concerns from routing and the FastAPI wiring.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Final

import httpx
from fastapi import Request, Response
from fastapi.responses import StreamingResponse

from .middleware import ChatPayload

logger: Final = logging.getLogger("gateway.proxy")

# Hop-by-hop / connection-specific headers that must not be relayed upstream.
_HOP_BY_HOP: Final[frozenset[str]] = frozenset(
    {
        "host",
        "content-length",
        "connection",
        "keep-alive",
        "transfer-encoding",
        "accept-encoding",
    }
)


def forward_headers(request: Request) -> dict[str, str]:
    """Filter inbound headers so we can safely re-send them upstream.

    Notably preserves ``Authorization`` so per-tenant API keys pass through.
    """
    return {k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP}


async def proxy_streaming(
    client: httpx.AsyncClient,
    url: str,
    payload: ChatPayload,
    headers: dict[str, str],
) -> StreamingResponse:
    r"""Forward an SSE streaming completion, relaying raw event bytes.

    We stream upstream chunks verbatim so OpenAI's ``data: {...}\n\n`` event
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


async def proxy_buffered(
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
