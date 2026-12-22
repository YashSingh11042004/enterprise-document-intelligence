"""Data types shared by the job queue and the worker."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final

MAX_JOB_TYPE_LENGTH: Final[int] = 100
MAX_IDEMPOTENCY_KEY_LENGTH: Final[int] = 200
MAX_ERROR_CHARS: Final[int] = 2000
DEFAULT_MAX_ATTEMPTS: Final[int] = 3

_JOB_TYPE_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_.:\-]+")


class JobStatus(str, Enum):
    """Lifecycle states of a job.

    * ``QUEUED``: ready to be leased as soon as ``available_at`` has passed.
    * ``LEASED``: held by a worker until ``lease_expires_at``.
    * ``SUCCEEDED``: the handler completed and the result was acknowledged.
    * ``FAILED``: the last attempt failed. The job waits for its backoff to
      expire and is then eligible for another lease.
    * ``DEAD``: retries are exhausted or the failure was permanent. The job
      stays here until it is explicitly revived.
    """

    QUEUED = "queued"
    LEASED = "leased"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DEAD = "dead"

    @property
    def is_terminal(self) -> bool:
        """True for states that no worker will pick up again without intervention."""
        return self in (JobStatus.SUCCEEDED, JobStatus.DEAD)


class PermanentJobError(Exception):
    """Raise from a handler to dead-letter a job without further retries."""


class LeaseLostError(RuntimeError):
    """The caller no longer holds the lease it tried to act on.

    This happens when the lease expired and the job was requeued, or when the
    supplied lease token does not match the current one.
    """


class JobQueueError(RuntimeError):
    """A queue operation was rejected because of the job's current state."""


@dataclass(frozen=True)
class Job:
    """A snapshot of one row in the job queue.

    ``lease_token`` is only populated on the snapshot returned by
    :meth:`JobQueue.lease`. It must be passed back to ack, nack or extend.
    """

    id: int
    job_type: str
    payload: dict[str, Any]
    status: JobStatus
    priority: int
    attempts: int
    max_attempts: int
    available_at: float
    created_at: float
    updated_at: float
    idempotency_key: str | None = None
    lease_owner: str | None = None
    lease_token: str | None = field(default=None, repr=False)
    lease_expires_at: float | None = None
    last_error: str | None = None
    result: Any = None
    completed_at: float | None = None

    @property
    def attempts_remaining(self) -> int:
        """How many more attempts the job may make before dead-lettering."""
        return max(self.max_attempts - self.attempts, 0)


def validate_job_type(job_type: str) -> str:
    """Return a cleaned job type name.

    Raises:
        ValueError: If the name is empty, too long, or uses unsupported characters.
    """
    if not isinstance(job_type, str):
        raise ValueError("job_type must be a string")
    cleaned = job_type.strip()
    if not cleaned or len(cleaned) > MAX_JOB_TYPE_LENGTH:
        raise ValueError(f"job_type must be 1-{MAX_JOB_TYPE_LENGTH} characters")
    if not _JOB_TYPE_RE.fullmatch(cleaned):
        raise ValueError("job_type may contain only letters, digits, '_', '.', ':' and '-'")
    return cleaned


def validate_idempotency_key(key: str | None) -> str | None:
    """Return a stripped idempotency key, or None when no key is supplied.

    Raises:
        ValueError: If a non-empty key is too long or contains control characters.
    """
    if key is None:
        return None
    if not isinstance(key, str):
        raise ValueError("idempotency_key must be a string")
    cleaned = key.strip()
    if not cleaned:
        raise ValueError("idempotency_key must not be blank")
    if len(cleaned) > MAX_IDEMPOTENCY_KEY_LENGTH:
        raise ValueError(f"idempotency_key longer than {MAX_IDEMPOTENCY_KEY_LENGTH} characters")
    if any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("idempotency_key must not contain control characters")
    return cleaned


def truncate_error(message: str) -> str:
    """Trim an error message to :data:`MAX_ERROR_CHARS` characters with a marker."""
    if len(message) <= MAX_ERROR_CHARS:
        return message
    marker = "...[truncated]"
    return message[: MAX_ERROR_CHARS - len(marker)] + marker


def describe_exception(exc: BaseException) -> str:
    """Format an exception as ``ExceptionType: message`` for storage."""
    text = str(exc).strip()
    name = type(exc).__name__
    return truncate_error(f"{name}: {text}" if text else name)
