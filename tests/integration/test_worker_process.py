"""The worker process itself: what a signal, an idle queue and a lost database do to it."""

import os
import signal
import threading
from collections.abc import Iterator
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import OperationalError

from apps.worker import main
from nexus.core.config import Settings

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _handlers() -> Iterator[None]:
    """run_worker installs its own, and pytest needs the originals back."""
    saved = {name: signal.getsignal(name) for name in (signal.SIGINT, signal.SIGTERM)}
    yield
    for name, handler in saved.items():
        signal.signal(name, handler)


class _Fake:
    """Stands in for the Worker: a script of what each call to run_next should do."""

    def __init__(self, script: list[object], abandoned: tuple[UUID, ...] = ()) -> None:
        self.script = script
        self.abandoned = abandoned
        self.calls = 0
        self.swept = 0

    def fail_abandoned(self) -> tuple[UUID, ...]:
        self.swept += 1
        return self.abandoned if self.swept == 1 else ()

    def run_next(self) -> object:
        step = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        if step == "stop":
            os.kill(os.getpid(), signal.SIGTERM)
            return uuid4()
        return step


def _worker(monkeypatch: pytest.MonkeyPatch, fake: _Fake) -> None:
    monkeypatch.setattr(main, "Worker", lambda *_, **__: fake)


def test_a_signal_stops_the_worker_after_the_run_it_is_executing(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    abandoned = uuid4()
    fake = _Fake([uuid4(), "stop", uuid4()], abandoned=(abandoned,))
    _worker(monkeypatch, fake)

    with caplog.at_level("ERROR"):
        main.run_worker(settings, poll_seconds=0.01)

    assert fake.calls == 2, "the run in hand finished, and nothing was started after it"
    swept = [record for record in caplog.records if "abandoned" in record.message]
    assert [record.run_id for record in swept] == [str(abandoned)]  # type: ignore[attr-defined]


def test_a_lost_database_is_retried_rather_than_ending_the_worker(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _Fake([OperationalError("select 1", {}, Exception("no server")), "stop"])
    _worker(monkeypatch, fake)

    with caplog.at_level("ERROR"):
        main.run_worker(settings, poll_seconds=0.01)

    assert fake.calls == 2
    assert "database unavailable" in caplog.text


def test_a_lost_database_ends_a_run_until_idle_instead_of_waiting_for_one(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is going to arrive from a terminal that has stopped, so it is an error there."""
    fake = _Fake([OperationalError("select 1", {}, Exception("no server"))])
    _worker(monkeypatch, fake)

    with pytest.raises(OperationalError):
        main.run_worker(settings, until_idle=True, poll_seconds=0.01)


def test_an_empty_queue_is_waited_on_rather_than_spun_through(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    fake = _Fake([None])
    _worker(monkeypatch, fake)

    class _Stopping(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            waits.append(timeout or 0.0)
            self.set()
            return True

    monkeypatch.setattr(threading, "Event", _Stopping)
    main.run_worker(settings, poll_seconds=0.25)

    assert waits == [0.25], "one wait of the stated length, then the stop it was set to"
    assert fake.calls == 1
