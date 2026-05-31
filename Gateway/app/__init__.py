"""DeepTech LLM Gateway package.

Kept intentionally import-light: the FastAPI app lives in :mod:`app.main` so
that lightweight modules (``app.config``, ``app.routing``, ``app.middleware``)
can be imported in tests without pulling in heavyweight web dependencies.
"""

__version__ = "1.0.0"
