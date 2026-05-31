"""Async middleware pipeline (RAG / LangGraph injection point).

This is the seam where future retrieval-augmented generation or LangGraph
orchestration is injected. Register hooks via :meth:`MiddlewarePipeline.use`;
each runs in order over every chat request *before* it is forwarded upstream.

Deliberately free of web/HTTP dependencies so it can be tested in isolation.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Final

logger: Final = logging.getLogger("gateway.middleware")

# An OpenAI-style JSON chat payload. Kept loose (``dict``) because the gateway
# is a transparent proxy and must not drop unknown fields that downstream tools
# or future model versions introduce.
ChatPayload = dict[str, Any]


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

    Register RAG retrievers, prompt rewriters, or a LangGraph entrypoint::

        pipeline.use(my_rag_retriever)
        pipeline.use(my_guardrail_filter)
    """

    def __init__(self) -> None:
        self._hooks: list[Middleware] = []

    def use(self, hook: Middleware) -> Middleware:
        """Register a middleware. Usable as a decorator."""
        self._hooks.append(hook)
        logger.info("registered middleware: %s", getattr(hook, "__name__", repr(hook)))
        return hook

    @property
    def hooks(self) -> tuple[Middleware, ...]:
        """Registered hooks, in execution order (read-only view)."""
        return tuple(self._hooks)

    async def run(self, ctx: RequestContext) -> RequestContext:
        for hook in self._hooks:
            ctx = await hook(ctx)
        return ctx


pipeline: Final = MiddlewarePipeline()


@pipeline.use
async def passthrough(ctx: RequestContext) -> RequestContext:
    """Default hook: forwards the request unchanged.

    Swap the body of this function (or register additional hooks via
    ``pipeline.use``) to enrich ``ctx.payload['messages']`` with retrieved
    documents or to delegate to a LangGraph runnable.
    """
    return ctx
