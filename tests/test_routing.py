"""Unit tests for alias -> backend routing."""

from __future__ import annotations

import pytest

from app.routing import GatewayError, ModelRouter

ROUTES = {
    "qwen3.6": "http://vllm-qwen:8000",
    "deepseek-v2": "http://vllm-deepseek:8001/",  # trailing slash on purpose
    "coder-lite": "http://vllm-coder-lite:8002",
}


@pytest.fixture()
def router() -> ModelRouter:
    return ModelRouter(ROUTES)


def test_aliases_exposes_all_routes(router: ModelRouter) -> None:
    assert set(router.aliases) == {"qwen3.6", "deepseek-v2", "coder-lite"}


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("qwen3.6", "http://vllm-qwen:8000"),
        ("deepseek-v2", "http://vllm-deepseek:8001"),  # trailing slash stripped
        ("coder-lite", "http://vllm-coder-lite:8002"),
    ],
)
def test_resolve_known_aliases(router: ModelRouter, alias: str, expected: str) -> None:
    assert router.resolve(alias) == expected


def test_resolve_missing_model_is_400(router: ModelRouter) -> None:
    with pytest.raises(GatewayError) as exc:
        router.resolve(None)
    assert exc.value.status_code == 400


def test_resolve_empty_model_is_400(router: ModelRouter) -> None:
    with pytest.raises(GatewayError) as exc:
        router.resolve("")
    assert exc.value.status_code == 400


def test_resolve_unknown_model_is_404(router: ModelRouter) -> None:
    with pytest.raises(GatewayError) as exc:
        router.resolve("gpt-imaginary")
    assert exc.value.status_code == 404
    assert "gpt-imaginary" in exc.value.message


def test_router_copies_routes_defensively() -> None:
    routes = {"a": "http://a:1"}
    router = ModelRouter(routes)
    routes["b"] = "http://b:2"  # external mutation must not leak in
    assert router.aliases == ["a"]
