"""Durable, offline job queue and worker built on ``sqlite3``.

Typical use::

    queue = JobQueue("jobs.db")
    registry = HandlerRegistry()

    @registry.handler("extract")
    def run_extract(job: Job) -> dict:
        return {"pages": job.payload["pages"]}

    queue.enqueue("extract", {"pages": 3}, idempotency_key="doc-42")
    worker = Worker(queue, registry, max_workers=4)
    worker.drain()
"""
from .models import (
    DEFAULT_MAX_ATTEMPTS,
    MAX_ERROR_CHARS,
    Job,
    JobQueueError,
    JobStatus,
    LeaseLostError,
    PermanentJobError,
    describe_exception,
    truncate_error,
    validate_idempotency_key,
    validate_job_type,
)
from .queue import JobQueue
from .worker import Handler, HandlerRegistry, JobOutcome, Worker, WorkerStats

__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "MAX_ERROR_CHARS",
    "Handler",
    "HandlerRegistry",
    "Job",
    "JobOutcome",
    "JobQueue",
    "JobQueueError",
    "JobStatus",
    "LeaseLostError",
    "PermanentJobError",
    "Worker",
    "WorkerStats",
    "describe_exception",
    "truncate_error",
    "validate_idempotency_key",
    "validate_job_type",
]
