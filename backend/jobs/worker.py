"""Worker that leases jobs from a :class:`JobQueue` and runs registered handlers.

Design
------
* A :class:`HandlerRegistry` maps job types to callables. A worker only leases
  job types it has a handler for, so jobs meant for other workers stay queued.
* Concurrency is bounded by ``max_workers``. A semaphore holds one slot per job
  from lease until its outcome is recorded, so no more than ``max_workers``
  jobs are ever leased and running at once.
* :meth:`Worker.run_once` processes exactly one job synchronously. Tests and
  one-shot scripts use it. :meth:`Worker.start` runs a background dispatcher
  thread for long-lived processes.
* :meth:`Worker.stop` stops leasing new work and waits for in-flight jobs to
  finish, up to an optional timeout. Jobs still running after the timeout keep
  their leases, and the queue reclaims them if they expire.
* A handler that raises :class:`PermanentJobError` is dead-lettered at once.
  Any other exception is recorded and the job is retried with backoff until
  its attempts run out.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final

from .models import (
    Job,
    JobStatus,
    LeaseLostError,
    PermanentJobError,
    describe_exception,
    validate_job_type,
)
from .queue import JobQueue

logger = logging.getLogger(__name__)

Handler = Callable[[Job], Any]

_MIN_SLOT_WAIT: Final[float] = 0.01


class HandlerRegistry:
    """Thread-safe mapping from job type to handler callable."""

    def __init__(self) -> None:
        self._handlers: dict[str, Handler] = {}
        self._lock = threading.Lock()

    def register(self, job_type: str, handler: Handler, *, replace: bool = False) -> None:
        """Register ``handler`` for ``job_type``.

        Raises:
            TypeError: If ``handler`` is not callable.
            ValueError: If the job type is invalid, or already registered and
                ``replace`` is False.
        """
        name = validate_job_type(job_type)
        if not callable(handler):
            raise TypeError("handler must be callable")
        with self._lock:
            if name in self._handlers and not replace:
                raise ValueError(f"a handler for {name!r} is already registered")
            self._handlers[name] = handler

    def handler(self, job_type: str) -> Callable[[Handler], Handler]:
        """Decorator form of :meth:`register`."""

        def decorator(fn: Handler) -> Handler:
            self.register(job_type, fn)
            return fn

        return decorator

    def get(self, job_type: str) -> Handler | None:
        """Return the handler for ``job_type``, or None."""
        with self._lock:
            return self._handlers.get(job_type)

    def job_types(self) -> list[str]:
        """Sorted list of registered job types."""
        with self._lock:
            return sorted(self._handlers)

    def __contains__(self, job_type: object) -> bool:
        with self._lock:
            return job_type in self._handlers

    def __len__(self) -> int:
        with self._lock:
            return len(self._handlers)


@dataclass(frozen=True)
class JobOutcome:
    """What happened to one job during a worker pass.

    ``status`` is None when the lease was lost before the outcome could be
    recorded. In that case the queue, not this worker, decides the job's fate.
    """

    job_id: int
    job_type: str
    status: JobStatus | None
    attempts: int
    error: str | None = None
    result: Any = None


class WorkerStats:
    """Thread-safe counters describing a worker's history."""

    _FIELDS = ("processed", "succeeded", "failed", "dead", "lease_lost")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = dict.fromkeys(self._FIELDS, 0)

    def bump(self, name: str, amount: int = 1) -> None:
        """Increase a counter by ``amount``."""
        if name not in self._counts:
            raise KeyError(name)
        with self._lock:
            self._counts[name] += amount

    def snapshot(self) -> dict[str, int]:
        """Return a copy of all counters."""
        with self._lock:
            return dict(self._counts)


class Worker:
    """Leases jobs from a queue and runs their handlers in a bounded pool.

    Args:
        queue: The job queue to consume from.
        registry: Handlers keyed by job type.
        worker_id: Name recorded on each lease. Generated when omitted.
        max_workers: Maximum number of jobs running at once.
        poll_interval: Seconds to sleep when the queue has nothing ready.

    Raises:
        ValueError: If ``max_workers`` is below 1 or ``poll_interval`` is negative.
    """

    def __init__(
        self,
        queue: JobQueue,
        registry: HandlerRegistry,
        *,
        worker_id: str | None = None,
        max_workers: int = 4,
        poll_interval: float = 0.25,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if poll_interval < 0:
            raise ValueError("poll_interval must be non-negative")
        self._queue = queue
        self._registry = registry
        self._max_workers = max_workers
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self._poll_interval = poll_interval
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=self.worker_id)
        self._slots = threading.BoundedSemaphore(max_workers)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_lock = threading.Lock()
        self._stats = WorkerStats()
        self._closed = False

    @property
    def max_workers(self) -> int:
        """Maximum number of concurrently running jobs."""
        return self._max_workers

    @property
    def is_running(self) -> bool:
        """True while the background dispatcher thread is alive."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def stats(self) -> dict[str, int]:
        """Snapshot of processed, succeeded, failed, dead and lease-lost counters."""
        return self._stats.snapshot()

    # ------------------------------------------------------------------
    # Synchronous processing
    # ------------------------------------------------------------------

    def run_once(self) -> JobOutcome | None:
        """Lease and fully process one job in the calling thread.

        Returns:
            The outcome, or None when no job of a registered type is ready.
        """
        self._ensure_open()
        with self._slot():
            job = self._lease_one()
            if job is None:
                return None
            future = self._pool.submit(self._invoke, job)
            return self._finalize(job, future)

    def drain(self, max_jobs: int | None = None) -> list[JobOutcome]:
        """Process jobs one at a time until the queue has nothing ready.

        Args:
            max_jobs: Stop after this many jobs. No limit when None.
        """
        outcomes: list[JobOutcome] = []
        while max_jobs is None or len(outcomes) < max_jobs:
            outcome = self.run_once()
            if outcome is None:
                break
            outcomes.append(outcome)
        return outcomes

    # ------------------------------------------------------------------
    # Background processing
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background dispatcher thread. Idempotent while running.

        Raises:
            RuntimeError: If the worker has been closed.
        """
        self._ensure_open()
        with self._thread_lock:
            if self.is_running:
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._dispatch_loop,
                name=f"{self.worker_id}-dispatch",
                daemon=True,
            )
            self._thread.start()
        logger.info("worker %s started with %d slot(s)", self.worker_id, self._max_workers)

    def stop(self, timeout: float | None = None) -> bool:
        """Stop leasing new jobs and wait for in-flight jobs to finish.

        Args:
            timeout: Maximum seconds to wait. Waits indefinitely when None.

        Returns:
            True when the dispatcher exited and every in-flight job finished
            within the timeout.
        """
        self._stop_event.set()
        deadline = None if timeout is None else time.monotonic() + timeout
        thread = self._thread
        if thread is not None:
            thread.join(self._remaining(deadline))
            if thread.is_alive():
                return False
        acquired = 0
        try:
            for _ in range(self._max_workers):
                if not self._slots.acquire(timeout=self._remaining(deadline)):
                    return False
                acquired += 1
            return True
        finally:
            for _ in range(acquired):
                self._slots.release()

    def close(self, timeout: float | None = None) -> bool:
        """Stop the worker and release its thread pool. The worker cannot be restarted."""
        clean = self.stop(timeout)
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=clean, cancel_futures=not clean)
        return clean

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _remaining(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return max(deadline - time.monotonic(), 0.0)

    @contextmanager
    def _slot(self) -> Iterator[None]:
        self._slots.acquire()
        try:
            yield
        finally:
            self._slots.release()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("worker is closed")

    def _lease_one(self) -> Job | None:
        job_types = self._registry.job_types()
        if not job_types:
            return None
        return self._queue.lease(self.worker_id, job_types=job_types)

    def _invoke(self, job: Job) -> Any:
        handler = self._registry.get(job.job_type)
        if handler is None:
            raise PermanentJobError(f"no handler registered for {job.job_type!r}")
        return handler(job)

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._slots.acquire(timeout=max(self._poll_interval, _MIN_SLOT_WAIT)):
                continue
            try:
                job = self._lease_one()
            except Exception:
                logger.exception("worker %s could not lease a job", self.worker_id)
                self._slots.release()
                self._stop_event.wait(self._poll_interval)
                continue
            if job is None:
                self._slots.release()
                self._stop_event.wait(self._poll_interval)
                continue
            try:
                future = self._pool.submit(self._invoke, job)
            except RuntimeError:
                self._slots.release()
                self._return_unstarted(job)
                break
            future.add_done_callback(lambda fut, leased=job: self._on_done(leased, fut))

    def _on_done(self, job: Job, future: Future[Any]) -> None:
        try:
            self._finalize(job, future)
        except Exception:
            logger.exception("failed to record outcome for job %s", job.id)
        finally:
            self._slots.release()

    def _return_unstarted(self, job: Job) -> None:
        if job.lease_token is None:
            return
        try:
            self._queue.nack(job.id, job.lease_token, "worker shut down before the job started")
        except LeaseLostError:
            self._stats.bump("lease_lost")

    def _finalize(self, job: Job, future: Future[Any]) -> JobOutcome:
        self._stats.bump("processed")
        token = job.lease_token or ""
        try:
            value = future.result()
        except PermanentJobError as exc:
            return self._record_failure(job, token, describe_exception(exc), retry=False)
        except CancelledError:
            return self._record_failure(job, token, "CancelledError: worker stopped", retry=True)
        except Exception as exc:
            logger.warning("job %s (%s) failed: %s", job.id, job.job_type, describe_exception(exc))
            return self._record_failure(job, token, describe_exception(exc), retry=True)
        try:
            acked = self._queue.ack(job.id, token, result=value)
        except LeaseLostError as exc:
            logger.warning("job %s finished after losing its lease: %s", job.id, exc)
            self._stats.bump("lease_lost")
            return JobOutcome(job.id, job.job_type, None, job.attempts, error=str(exc))
        self._stats.bump("succeeded")
        return JobOutcome(job.id, job.job_type, acked.status, acked.attempts, result=value)

    def _record_failure(self, job: Job, token: str, message: str, *, retry: bool) -> JobOutcome:
        try:
            updated = self._queue.nack(job.id, token, message, retry=retry)
        except LeaseLostError as exc:
            logger.warning("job %s failed after losing its lease: %s", job.id, exc)
            self._stats.bump("lease_lost")
            return JobOutcome(job.id, job.job_type, None, job.attempts, error=message)
        if updated.status is JobStatus.DEAD:
            self._stats.bump("dead")
        else:
            self._stats.bump("failed")
        return JobOutcome(job.id, job.job_type, updated.status, updated.attempts, error=message)
