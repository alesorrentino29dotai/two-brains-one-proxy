"""Model-alias routing.

Pure, dependency-free logic that maps an incoming ``model`` alias to the
upstream OpenAI-compatible base URL. Isolated here so it can be unit-tested
without importing FastAPI or httpx.
"""

from __future__ import annotations


class GatewayError(Exception):
    """Raised when a request cannot be routed to a backend.

    Carries an HTTP ``status_code`` so the web layer can translate it into a
    proper response without re-deriving intent.
    """

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class ModelRouter:
    """Resolves a model alias to its upstream base URL."""

    def __init__(self, routes: dict[str, str]) -> None:
        self._routes = dict(routes)

    @property
    def aliases(self) -> list[str]:
        return list(self._routes)

    def resolve(self, model_alias: str | None) -> str:
        """Return the upstream base URL for ``model_alias``.

        Raises:
            GatewayError: 400 if the alias is missing, 404 if unknown.
        """
        if not model_alias:
            raise GatewayError(400, "Request body is missing required 'model' field.")
        base_url = self._routes.get(model_alias)
        if base_url is None:
            raise GatewayError(
                404,
                f"Unknown model '{model_alias}'. Known aliases: {self.aliases}.",
            )
        return base_url.rstrip("/")
