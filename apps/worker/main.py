"""The worker process: executes queued runs until it is told to stop."""

import logging
import signal
import threading

from sqlalchemy.exc import OperationalError

from nexus.core.config import Settings
from nexus.core.database import create_database_engine
from nexus.core.storage import LocalObjectStore
from nexus.experiments.worker import Worker

logger = logging.getLogger(__name__)


def run_worker(settings: Settings, *, until_idle: bool = False, poll_seconds: float = 2.0) -> None:
    """Process runs. SIGINT or SIGTERM stops the worker after the current run."""
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    engine = create_database_engine(settings)
    worker = Worker(engine, LocalObjectStore(settings.object_storage_path), settings.ml_n_jobs)
    logger.info("worker started")
    try:
        while not stop.is_set():
            try:
                for run_id in worker.fail_abandoned():
                    logger.error("abandoned run marked as failed", extra={"run_id": str(run_id)})
                executed = worker.run_next()
            except OperationalError:
                if until_idle:
                    raise
                logger.exception("database unavailable; retrying")
                executed = None
            if executed is None:
                if until_idle:
                    return
                stop.wait(poll_seconds)
    finally:
        engine.dispose()
        logger.info("worker stopped")
