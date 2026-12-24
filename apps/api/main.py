from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from apps.api.errors import ErrorResponse, install_error_handlers
from apps.api.middleware import (
    BodySizeLimitMiddleware,
    CrossSiteWriteMiddleware,
    RateLimitMiddleware,
    RequestMiddleware,
)
from apps.api.routes import datasets, keys, notes, projects, runs, system
from apps.dashboard import install as install_dashboard
from apps.dashboard.routes import PREFIX as DASHBOARD_PREFIX
from nexus import __version__
from nexus.core.config import Settings, get_settings
from nexus.core.database import create_database_engine, create_session_factory
from nexus.core.logging import configure_logging
from nexus.core.ratelimit import RateLimiter
from nexus.core.storage import LocalObjectStore

_DESCRIPTION = (
    "Experimental biomedical AI research platform. For research and education only: "
    "not validated for, and not to be used for, diagnosis or treatment."
)
# The limit for JSON bodies, and the room for a manifest on top of two data files.
_MAX_JSON_BYTES = 1024 * 1024
_ERRORS: dict[int | str, dict[str, Any]] = {"default": {"model": ErrorResponse}}


def create_app(settings: Settings | None = None) -> FastAPI:
    """Reads the environment unless settings are given."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    engine = create_database_engine(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        engine.dispose()

    prefix = settings.api_v1_prefix
    app = FastAPI(
        title=settings.app_name,
        description=_DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
        openapi_url=f"{prefix}/openapi.json",
        responses=_ERRORS,
    )
    app.state.settings = settings
    app.state.sessions = create_session_factory(engine)
    app.state.store = LocalObjectStore(settings.object_storage_path)

    install_error_handlers(app)
    for module in (system, keys, projects, datasets, runs, notes):
        app.include_router(module.router, prefix=prefix)
    if settings.dashboard_enabled:
        # Installed after the API's error handlers, because it answers dashboard paths with a
        # page and hands every other path back to them.
        install_dashboard(app, settings)

    # The middleware added last runs first.
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=_MAX_JSON_BYTES,
        upload_prefix=f"{prefix}/datasets",
        max_upload_bytes=2 * settings.max_upload_bytes + _MAX_JSON_BYTES,
    )
    if settings.rate_limit_per_minute:
        app.add_middleware(
            RateLimitMiddleware,
            limiter=RateLimiter(settings.rate_limit_per_minute, settings.rate_limit_burst),
            exempt_paths=frozenset({f"{prefix}/health", f"{prefix}/ready"}),
            exempt_prefixes=(f"{DASHBOARD_PREFIX}/static",),
        )
    app.add_middleware(CrossSiteWriteMiddleware, allowed_origins=settings.cors_origins)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID"],
        )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.add_middleware(RequestMiddleware)
    return app
