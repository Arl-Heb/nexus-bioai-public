"""The token bucket: refusal, refill, isolation between callers and a bounded table."""

import pytest

from nexus.core.ratelimit import MAX_TRACKED, RateLimiter


def test_a_caller_may_send_its_burst_and_no_more() -> None:
    limiter = RateLimiter(per_minute=60, burst=3)
    assert [limiter.check("a", now=0.0).allowed for _ in range(3)] == [True, True, True]
    refused = limiter.check("a", now=0.0)
    assert not refused.allowed
    assert refused.remaining == 0
    assert refused.retry_after_seconds == 1


def test_waiting_long_enough_is_allowed_again() -> None:
    limiter = RateLimiter(per_minute=60, burst=1)
    assert limiter.check("a", now=0.0).allowed
    refused = limiter.check("a", now=0.0)
    assert not refused.allowed
    assert limiter.check("a", now=float(refused.retry_after_seconds)).allowed


def test_a_bucket_refills_no_further_than_its_burst() -> None:
    limiter = RateLimiter(per_minute=60, burst=2)
    assert limiter.check("a", now=0.0).allowed
    assert [limiter.check("a", now=3600.0).allowed for _ in range(2)] == [True, True]
    assert not limiter.check("a", now=3600.0).allowed


def test_callers_do_not_share_an_allowance() -> None:
    limiter = RateLimiter(per_minute=60, burst=1)
    assert limiter.check("a", now=0.0).allowed
    assert limiter.check("b", now=0.0).allowed
    assert not limiter.check("a", now=0.0).allowed


def test_remaining_counts_down() -> None:
    limiter = RateLimiter(per_minute=600, burst=3)
    assert [limiter.check("a", now=0.0).remaining for _ in range(3)] == [2, 1, 0]


def test_the_table_of_callers_stays_bounded() -> None:
    limiter = RateLimiter(per_minute=60, burst=1)
    for index in range(MAX_TRACKED + 50):
        limiter.check(f"caller-{index}", now=0.0)
    assert len(limiter._buckets) == MAX_TRACKED
    # The oldest callers were dropped, which only ever grants a fresh allowance.
    assert limiter.check("caller-0", now=0.0).allowed


def test_forgetting_a_caller_clears_its_bucket() -> None:
    limiter = RateLimiter(per_minute=60, burst=1)
    limiter.check("a", now=0.0)
    limiter.forget("a")
    assert limiter.check("a", now=0.0).allowed


@pytest.mark.parametrize(("per_minute", "burst"), [(0, 1), (-1, 1), (60, 0)])
def test_a_limit_below_one_is_refused(per_minute: int, burst: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        RateLimiter(per_minute=per_minute, burst=burst)
