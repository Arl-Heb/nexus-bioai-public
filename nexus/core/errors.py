"""Errors callers should handle.

Messages can reach API clients: no secrets, paths or raw data in them.
"""

from typing import Any


class NexusError(Exception):
    code = "nexus_error"

    def __init__(self, message: str, details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or []


class NotFoundError(NexusError):
    code = "not_found"


class ConflictError(NexusError):
    code = "conflict"


class InvalidInputError(NexusError):
    """Well formed, but we can't use it."""

    code = "invalid_input"


class AuthenticationError(NexusError):
    """No valid key."""

    code = "authentication_required"


class AuthorizationError(NexusError):
    """Valid key, not allowed."""

    code = "permission_denied"


class StorageError(NexusError):
    """A file is missing or its checksum doesn't match."""

    code = "storage_error"


class GpuUnavailableError(NexusError):
    code = "gpu_unavailable"


class ToolUnavailableError(NexusError):
    """An external program or service is missing or broken."""

    code = "tool_unavailable"


class RateLimitedError(NexusError):
    code = "rate_limited"

    def __init__(self, message: str, retry_after_seconds: int) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class QuotaExceededError(NexusError):
    code = "storage_quota_exceeded"
