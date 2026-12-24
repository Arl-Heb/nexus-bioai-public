"""A token bucket per caller, in memory.

Each API process counts on its own, so two workers allow twice the rate. For an exact limit use the
reverse proxy.
"""

from collections import OrderedDict
from dataclasses import dataclass
from time import monotonic

# So a flood of callers can't eat memory. A dropped bucket just starts again full.
MAX_TRACKED = 10_000


@dataclass(frozen=True)
class Decision:
    allowed: bool
    remaining: int
    retry_after_seconds: int


class RateLimiter:
    """`per_minute` on average, `burst` at once."""

    def __init__(self, per_minute: int, burst: int | None = None) -> None:
        if per_minute < 1:
            raise ValueError("per_minute must be at least 1")
        self._rate = per_minute / 60.0
        self._capacity = float(burst if burst is not None else per_minute)
        if self._capacity < 1:
            raise ValueError("burst must be at least 1")
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def check(self, caller: str, *, now: float | None = None) -> Decision:
        moment = monotonic() if now is None else now
        tokens, last = self._buckets.pop(caller, (self._capacity, moment))
        tokens = min(self._capacity, tokens + (moment - last) * self._rate)
        if tokens < 1.0:
            self._buckets[caller] = (tokens, moment)
            self._trim()
            # Round up, so that a client that waits exactly this long is allowed through.
            wait = (1.0 - tokens) / self._rate
            return Decision(False, 0, max(1, int(wait) + (wait > int(wait))))
        self._buckets[caller] = (tokens - 1.0, moment)
        self._trim()
        return Decision(True, int(tokens - 1.0), 0)

    def forget(self, caller: str) -> None:
        self._buckets.pop(caller, None)

    def _trim(self) -> None:
        while len(self._buckets) > MAX_TRACKED:
            self._buckets.popitem(last=False)
