"""Every failure has the same shape: {"error": {code, message, details, request_id}}."""

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from starlette.exceptions import HTTPException

from nexus.core.errors import (
    AuthenticationError,
    AuthorizationError,
    ConflictError,
    GpuUnavailableError,
    InvalidInputError,
    NexusError,
    NotFoundError,
    QuotaExceededError,
    RateLimitedError,
    ToolUnavailableError,
)
from nexus.core.logging import current_request_id

logger = logging.getLogger(__name__)

_STATUS: dict[type[NexusError], int] = {
    AuthenticationError: 401,
    AuthorizationError: 403,
    NotFoundError: 404,
    ConflictError: 409,
    InvalidInputError: 422,
    RateLimitedError: 429,
    QuotaExceededError: 507,
    GpuUnavailableError: 503,
    ToolUnavailableError: 503,
}
# Written out because the phrases in http.HTTPStatus change between Python versions.
_HTTP_CODES = {
    400: "bad_request",
    401: "authentication_required",
    403: "permission_denied",
    404: "not_found",
    405: "method_not_allowed",
    413: "content_too_large",
    429: "rate_limited",
    507: "storage_quota_exceeded",
    503: "not_ready",
}


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict[str, Any]]
    request_id: str | None


class ErrorResponse(BaseModel):
    error: ErrorBody


def error_response(
    status: int,
    code: str,
    message: str,
    details: list[dict[str, Any]] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body = ErrorBody(
        code=code, message=message, details=details or [], request_id=current_request_id()
    )
    return JSONResponse(ErrorResponse(error=body).model_dump(), status, headers)


def nexus_error_response(_: Request, error: NexusError) -> JSONResponse:
    status = next((s for kind, s in _STATUS.items() if isinstance(error, kind)), 500)
    if status == 500:
        logger.error("unexpected platform error", exc_info=error)
    # RFC 9110: a 401 says which scheme would work, and a 429 says how long to wait.
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    if isinstance(error, RateLimitedError):
        headers = {"Retry-After": str(error.retry_after_seconds)}
    return error_response(status, error.code, error.message, error.details, headers)


def validation_error_response(_: Request, error: RequestValidationError) -> JSONResponse:
    # Leave out the rejected input: it may be large or sensitive.
    details = [
        {"field": ".".join(map(str, item["loc"])), "message": item["msg"]}
        for item in error.errors()
    ]
    return error_response(422, "request_validation", "The request is not valid", details)


def http_error_response(_: Request, error: HTTPException) -> JSONResponse:
    code = _HTTP_CODES.get(error.status_code, "http_error")
    return error_response(error.status_code, code, str(error.detail), headers=error.headers)


def database_error_response(_: Request, error: Exception) -> JSONResponse:
    logger.error("database unavailable", exc_info=error)
    return error_response(503, "database_unavailable", "The database is not available")


def install_error_handlers(app: FastAPI) -> None:
    # Unexpected exceptions are handled in RequestMiddleware, which knows the request ID.
    app.exception_handler(NexusError)(nexus_error_response)
    app.exception_handler(RequestValidationError)(validation_error_response)
    app.exception_handler(HTTPException)(http_error_response)
    app.exception_handler(OperationalError)(database_error_response)
    app.exception_handler(PoolTimeoutError)(database_error_response)
