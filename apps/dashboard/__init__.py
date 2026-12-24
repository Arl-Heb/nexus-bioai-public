"""The dashboard. Kept apart from the API so the API can keep its JSON errors."""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from apps.api.errors import http_error_response, nexus_error_response
from apps.dashboard import routes
from apps.dashboard.auth import RoleRequiredError, SignInRequiredError
from apps.dashboard.routes import PREFIX
from nexus.core.config import Settings
from nexus.core.errors import (
    AuthenticationError,
    AuthorizationError,
    ConflictError,
    NexusError,
    NotFoundError,
)

STATIC = Path(__file__).parent / "static"


def install(app: FastAPI, settings: Settings) -> None:
    """Pages, stylesheets and HTML error pages."""
    app.include_router(routes.router, prefix=PREFIX)
    app.mount(f"{PREFIX}/static", StaticFiles(directory=STATIC), name="dashboard-static")

    @app.exception_handler(SignInRequiredError)
    def _sign_in(request: Request, _: Exception) -> Response:
        """Remembers where they were going."""
        return RedirectResponse(f"{PREFIX}/signin?next={request.url.path}", status_code=303)

    @app.exception_handler(RoleRequiredError)
    def _role(request: Request, error: Exception) -> Response:
        return routes.error_page(
            request, settings, "Not allowed for this key", str(error), status=403
        )

    @app.exception_handler(NexusError)
    def _nexus(request: Request, error: Exception) -> Response:
        if not isinstance(error, NexusError):  # pragma: no cover - registered for this type
            raise error
        if not request.url.path.startswith(PREFIX):
            return nexus_error_response(request, error)
        if isinstance(error, AuthenticationError):
            # The key stopped working while the page was open, so sign in again.
            return RedirectResponse(f"{PREFIX}/signin?next={request.url.path}", status_code=303)
        if isinstance(error, AuthorizationError):
            return routes.error_page(
                request, settings, "Not allowed for this key", str(error), status=403
            )
        if isinstance(error, NotFoundError):
            return routes.error_page(request, settings, "Not found", str(error), status=404)
        if isinstance(error, ConflictError):
            return routes.error_page(
                request, settings, "Nothing to show yet", str(error), status=409
            )
        return routes.error_page(request, settings, "That did not work", str(error), status=400)

    @app.exception_handler(HTTPException)
    def _http(request: Request, error: Exception) -> Response:
        if not isinstance(error, HTTPException):  # pragma: no cover - registered for this type
            raise error
        if request.url.path.startswith(PREFIX) and error.status_code == 404:
            return routes.error_page(
                request,
                settings,
                "Not found",
                "That page does not exist. The dashboard shows datasets, runs, reports and "
                "model cards.",
                status=404,
            )
        return http_error_response(request, error)
