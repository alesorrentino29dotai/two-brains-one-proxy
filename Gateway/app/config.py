"""Runtime configuration sourced from environment variables.

Kept as a plain class (rather than pydantic-settings) so it has zero
import-time side effects beyond reading ``os.environ`` and is trivial to
construct with overrides in tests.
"""

from __future__ import annotations

import os
from typing import Final


class Settings:
    """Gateway runtime settings.

    Parameters mirror environment variables but can be passed explicitly to
    make the object deterministic in tests.
    """

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        upstream_timeout: float | None = None,
        routes: dict[str, str] | None = None,
    ) -> None:
        self.host: str = host or os.getenv("GATEWAY_HOST", "0.0.0.0")
        self.port: int = port or int(os.getenv("GATEWAY_PORT", "4000"))
        self.upstream_timeout: float = upstream_timeout or float(
            os.getenv("UPSTREAM_TIMEOUT", "600")
        )

        # Model alias -> upstream OpenAI-compatible base URL.
        # This dict is the single source of truth for routing.
        self.routes: dict[str, str] = routes or {
            "qwen3.6": os.getenv("QWEN_BACKEND_URL", "http://vllm-qwen:8000"),
            "deepseek-v2": os.getenv("DEEPSEEK_BACKEND_URL", "http://vllm-deepseek:8001"),
            # 6GB-friendly default backend (see vllm-coder-lite in compose).
            "coder-lite": os.getenv("CODER_LITE_BACKEND_URL", "http://vllm-coder-lite:8002"),
        }


settings: Final = Settings()
