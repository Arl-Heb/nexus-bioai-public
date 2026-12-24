import logging
import re
import time
from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from apps.api.errors import error_response
from nexus.accounts.service import hash_token
from nexus.core.logging import log_context
from nexus.core.ratelimit import RateLimiter

logger = logging.getLogger(__name__)

_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class RequestMiddleware:
    """Request ids, logging, and crashes turned into plain 500s."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        supplied = Headers(scope=scope).get("x-request-id", "")
        request_id = supplied if _REQUEST_ID.fullmatch(supplied) else str(uuid4())
        started = time.perf_counter()
        status = 500
        response_started = False

        async def send_with_headers(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                status, response_started = message["status"], True
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Content-Type-Options"] = "nosniff"
            await send(message)

        with log_context(request_id=request_id):
            try:
                await self._app(scope, receive, send_with_headers)
            except Exception:
                logger.exception("unhandled error")
                if response_started:
                    raise
                response = error_response(500, "internal_error", "An internal error occurred")
                await response(scope, receive, send_with_headers)
            finally:
                logger.info(
                    "request",
                    extra={
                        "method": scope["method"],
                        "path": scope["path"],
                        "status": status,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    },
                )


class CrossSiteWriteMiddleware:
    """Refuse writes from other websites. Backs up the SameSite cookie."""

    def __init__(self, app: ASGIApp, allowed_origins: list[str]) -> None:
        self._app = app
        self._allowed = frozenset(allowed_origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] not in _SAFE_METHODS:
            headers = Headers(scope=scope)
            origin = headers.get("origin")
            own = f"{scope['scheme']}://{headers.get('host', '')}"
            if origin is not None and origin != own and origin not in self._allowed:
                response = error_response(
                    403, "cross_site_request", "Requests from this origin are not allowed"
                )
                await response(scope, receive, send)
                return
        await self._app(scope, receive, send)


class RateLimitMiddleware:
    """Counted per key (by its hash, so we never hold a token), or per address without one. Probes
    are exempt.
    """

    def __init__(
        self,
        app: ASGIApp,
        limiter: RateLimiter,
        exempt_paths: frozenset[str],
        exempt_prefixes: tuple[str, ...] = (),
    ) -> None:
        self._app = app
        self._limiter = limiter
        self._exempt = exempt_paths
        # Static files a page loads alongside itself, which would otherwise spend a browser's
        # whole allowance on the stylesheet rather than on the pages.
        self._exempt_prefixes = exempt_prefixes

    @staticmethod
    def _caller(scope: Scope) -> str:
        authorization = Headers(scope=scope).get("authorization", "")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return "key:" + hash_token(token.strip())
        client = scope.get("client")
        return "host:" + (client[0] if client else "unknown")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["path"] in self._exempt
            or (self._exempt_prefixes and scope["path"].startswith(self._exempt_prefixes))
        ):
            await self._app(scope, receive, send)
            return
        decision = self._limiter.check(self._caller(scope))
        if not decision.allowed:
            logger.warning("rate limited", extra={"path": scope["path"]})
            response = error_response(
                429,
                "rate_limited",
                "Too many requests. Wait and try again.",
                headers={"Retry-After": str(decision.retry_after_seconds)},
            )
            await response(scope, receive, send)
            return
        await self._app(scope, receive, send)


class BodySizeLimitMiddleware:
    """Counts bytes as they arrive, whatever Content-Length says. JSON bodies sit in memory, so only
    uploads can be big.
    """

    def __init__(
        self, app: ASGIApp, max_bytes: int, upload_prefix: str, max_upload_bytes: int
    ) -> None:
        self._app = app
        self._max_bytes = max_bytes
        self._upload_prefix = upload_prefix
        self._max_upload_bytes = max_upload_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        is_upload = scope["path"].startswith(self._upload_prefix)
        limit = self._max_upload_bytes if is_upload else self._max_bytes
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, f"The request is larger than {limit} bytes")
            return message

        await self._app(scope, limited_receive, send)
