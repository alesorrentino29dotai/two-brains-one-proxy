"""Unit tests for the async middleware pipeline.

Coroutines are driven with :func:`asyncio.run` so the suite needs no async
pytest plugin.
"""

from __future__ import annotations

import asyncio

from app.middleware import MiddlewarePipeline, RequestContext


def make_ctx() -> RequestContext:
    return RequestContext(model_alias="coder-lite", payload={"model": "coder-lite", "messages": []})


def test_empty_pipeline_returns_context_unchanged() -> None:
    pipeline = MiddlewarePipeline()
    ctx = make_ctx()
    result = asyncio.run(pipeline.run(ctx))
    assert result is ctx


def test_hooks_run_in_registration_order() -> None:
    pipeline = MiddlewarePipeline()
    order: list[str] = []

    @pipeline.use
    async def first(ctx: RequestContext) -> RequestContext:
        order.append("first")
        return ctx

    @pipeline.use
    async def second(ctx: RequestContext) -> RequestContext:
        order.append("second")
        return ctx

    asyncio.run(pipeline.run(make_ctx()))
    assert order == ["first", "second"]


def test_middleware_can_mutate_payload() -> None:
    """Simulates a RAG hook injecting a system message before forwarding."""
    pipeline = MiddlewarePipeline()

    @pipeline.use
    async def inject_context(ctx: RequestContext) -> RequestContext:
        ctx.payload.setdefault("messages", []).insert(
            0, {"role": "system", "content": "retrieved context"}
        )
        ctx.scratch["rag_hits"] = 1
        return ctx

    ctx = asyncio.run(pipeline.run(make_ctx()))
    assert ctx.payload["messages"][0]["content"] == "retrieved context"
    assert ctx.scratch["rag_hits"] == 1


def test_hooks_property_is_readonly_view() -> None:
    pipeline = MiddlewarePipeline()

    @pipeline.use
    async def hook(ctx: RequestContext) -> RequestContext:
        return ctx

    assert isinstance(pipeline.hooks, tuple)
    assert pipeline.hooks[0] is hook
