"""Durable job queue backed by the standard-library ``sqlite3`` module.

Semantics
---------
* **Priority**: higher ``priority`` leases first. Ties go to the job that
  became available earliest, then to the lower id.
* **Leases with visibility timeout**: :meth:`JobQueue.lease` hands a job to one
  worker for ``visibility_timeout`` seconds and returns a fresh lease token.
  Only that token can acknowledge or fail the job.
* **Expiry**: a lease that is not acknowledged before it expires is reclaimed
  by :meth:`JobQueue.requeue_expired`, which runs automatically at the start of
  every lease. A reclaimed job whose attempts are exhausted is dead-lettered.
* **Retries with exponential backoff**: :meth:`JobQueue.nack` schedules the next
  attempt at ``backoff_base * 2 ** (attempt - 1)`` seconds, capped at
  ``backoff_max``. When ``max_attempts`` is reached, or the failure is
  permanent, the job moves to ``dead``.
* **Idempotent enqueue**: an ``idempotency_key`` is unique across the table.
  Enqueuing the same key again returns the existing job unchanged.
* **Transactions**: every mutation runs inside ``BEGIN IMMEDIATE``, which takes
  the write lock up front. Combined with a process-local ``RLock``, two workers
  cannot lease the same job.

The clock is injectable so tests can move time forward without sleeping.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any, Final

from .models import (
    DEFAULT_MAX_ATTEMPTS,
    Job,
    JobQueueError,
    JobStatus,
    LeaseLostError,
    truncate_error,
    validate_idempotency_key,
    validate_job_type,
)

logger = logging.getLogger(__name__)

Clock = Callable[[], float]

_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_type TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL,
    available_at REAL NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    idempotency_key TEXT,
    lease_owner TEXT,
    lease_token TEXT,
    lease_expires_at REAL,
    last_error TEXT,
    result TEXT,
    completed_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS jobs_idempotency_key
    ON jobs (idempotency_key) WHERE idempotency_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS jobs_ready
    ON jobs (status, available_at, priority);
CREATE INDEX IF NOT EXISTS jobs_lease_expiry
    ON jobs (status, lease_expires_at);
"""

_READY_STATUSES: Final[tuple[str, str]] = (JobStatus.QUEUED.value, JobStatus.FAILED.value)
_MAX_LIST_LIMIT: Final[int] = 1000
_LEASE_EXPIRED_MESSAGE: Final[str] = "lease expired before the job was completed"


class JobQueue:
    """SQLite-backed job queue. Safe to share across threads.

    Args:
        path: Database file path, or ``":memory:"`` for a transient queue.
        clock: Function returning the current time in seconds.
        visibility_timeout: Default lease length in seconds.
        backoff_base: Delay in seconds before the first retry.
        backoff_max: Upper bound for any retry delay.
        default_max_attempts: Attempts allowed when enqueue does not specify one.

    Raises:
        ValueError: If a numeric setting is out of range.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] = ":memory:",
        *,
        clock: Clock = time.time,
        visibility_timeout: float = 30.0,
        backoff_base: float = 1.0,
        backoff_max: float = 300.0,
        default_max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        if visibility_timeout <= 0:
            raise ValueError("visibility_timeout must be positive")
        if backoff_base < 0 or backoff_max < backoff_base:
            raise ValueError("backoff_base must be >= 0 and backoff_max must be >= backoff_base")
        if default_max_attempts < 1:
            raise ValueError("default_max_attempts must be at least 1")
        self._clock = clock
        self._visibility_timeout = float(visibility_timeout)
        self._backoff_base = float(backoff_base)
        self._backoff_max = float(backoff_max)
        self._default_max_attempts = int(default_max_attempts)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(
            str(path),
            check_same_thread=False,
            isolation_level=None,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 30000")
            if str(path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(_SCHEMA)
        logger.debug("job queue opened at %s", path)

    # ------------------------------------------------------------------
    # Lifecycle and transaction helpers
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection. Further calls raise :class:`JobQueueError`."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> JobQueue:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._ensure_open()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _ensure_open(self) -> None:
        if self._closed:
            raise JobQueueError("job queue is closed")

    def _now(self) -> float:
        return float(self._clock())

    # ------------------------------------------------------------------
    # Producer side
    # ------------------------------------------------------------------

    def enqueue(
        self,
        job_type: str,
        payload: dict[str, Any] | None = None,
        *,
        priority: int = 0,
        max_attempts: int | None = None,
        idempotency_key: str | None = None,
        delay: float = 0.0,
    ) -> Job:
        """Add a job, or return the existing job with the same idempotency key.

        Args:
            job_type: Handler name the job should be dispatched to.
            payload: JSON-serialisable mapping passed to the handler.
            priority: Higher values are leased first.
            max_attempts: Attempts allowed before dead-lettering.
            idempotency_key: Optional key that makes repeated enqueues safe.
            delay: Seconds before the job first becomes eligible.

        Raises:
            ValueError: For invalid arguments or a non-serialisable payload.
        """
        kind = validate_job_type(job_type)
        key = validate_idempotency_key(idempotency_key)
        attempts_allowed = self._default_max_attempts if max_attempts is None else int(max_attempts)
        if attempts_allowed < 1:
            raise ValueError("max_attempts must be at least 1")
        if delay < 0:
            raise ValueError("delay must be non-negative")
        try:
            body = json.dumps(payload if payload is not None else {}, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"payload is not JSON-serialisable: {exc}") from exc
        now = self._now()
        with self._transaction() as conn:
            if key is not None:
                existing = conn.execute(
                    "SELECT * FROM jobs WHERE idempotency_key = ?", (key,)
                ).fetchone()
                if existing is not None:
                    logger.debug("enqueue deduplicated by idempotency key (job %s)", existing["id"])
                    return _row_to_job(existing)
            cursor = conn.execute(
                """
                INSERT INTO jobs (
                    job_type, payload, status, priority, attempts, max_attempts,
                    available_at, created_at, updated_at, idempotency_key
                ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
                """,
                (
                    kind,
                    body,
                    JobStatus.QUEUED.value,
                    int(priority),
                    attempts_allowed,
                    now + delay,
                    now,
                    now,
                    key,
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return _row_to_job(row)

    # ------------------------------------------------------------------
    # Consumer side
    # ------------------------------------------------------------------

    def lease(
        self,
        worker_id: str,
        *,
        job_types: Iterable[str] | None = None,
        visibility_timeout: float | None = None,
    ) -> Job | None:
        """Claim the next ready job for ``worker_id``.

        Expired leases are reclaimed first, so a crashed worker's job is
        available again without a separate maintenance task.

        Args:
            worker_id: Identifier recorded as the lease owner.
            job_types: Restrict the claim to these job types. An empty
                iterable returns None immediately.
            visibility_timeout: Lease length in seconds for this claim.

        Returns:
            The leased job with its ``lease_token`` set, or None when nothing is ready.
        """
        types: list[str] | None = None
        if job_types is not None:
            types = [validate_job_type(t) for t in job_types]
            if not types:
                return None
        duration = self._visibility_timeout if visibility_timeout is None else float(visibility_timeout)
        if duration <= 0:
            raise ValueError("visibility_timeout must be positive")
        token = uuid.uuid4().hex
        with self._transaction() as conn:
            now = self._now()
            self._requeue_expired_locked(conn, now)
            sql = (
                "SELECT id FROM jobs WHERE status IN (?, ?) AND available_at <= ?"
            )
            params: list[Any] = [*_READY_STATUSES, now]
            if types:
                placeholders = ", ".join("?" for _ in types)
                sql += f" AND job_type IN ({placeholders})"
                params.extend(types)
            sql += " ORDER BY priority DESC, available_at ASC, id ASC LIMIT 1"
            candidate = conn.execute(sql, params).fetchone()
            if candidate is None:
                return None
            conn.execute(
                """
                UPDATE jobs
                   SET status = ?, attempts = attempts + 1, lease_owner = ?,
                       lease_token = ?, lease_expires_at = ?, updated_at = ?
                 WHERE id = ?
                """,
                (
                    JobStatus.LEASED.value,
                    worker_id,
                    token,
                    now + duration,
                    now,
                    candidate["id"],
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (candidate["id"],)).fetchone()
        logger.debug("leased job %s to %s", row["id"], worker_id)
        return _row_to_job(row)

    def extend_lease(self, job_id: int, lease_token: str, seconds: float) -> float:
        """Push a live lease's expiry ``seconds`` into the future.

        Returns:
            The new expiry timestamp.

        Raises:
            LeaseLostError: If the lease is no longer held by ``lease_token``.
        """
        if seconds <= 0:
            raise ValueError("seconds must be positive")
        with self._transaction() as conn:
            now = self._now()
            self._require_live_lease(conn, job_id, lease_token, now)
            expires = now + seconds
            conn.execute(
                "UPDATE jobs SET lease_expires_at = ?, updated_at = ? WHERE id = ?",
                (expires, now, job_id),
            )
        return expires

    def ack(self, job_id: int, lease_token: str, result: Any = None) -> Job:
        """Mark a leased job as succeeded and store an optional JSON result.

        Raises:
            LeaseLostError: If the lease expired or belongs to another token.
            ValueError: If ``result`` is not JSON-serialisable.
        """
        body = None if result is None else json.dumps(result, sort_keys=True, default=str)
        with self._transaction() as conn:
            now = self._now()
            self._require_live_lease(conn, job_id, lease_token, now)
            conn.execute(
                """
                UPDATE jobs
                   SET status = ?, result = ?, last_error = NULL, lease_owner = NULL,
                       lease_token = NULL, lease_expires_at = NULL,
                       completed_at = ?, updated_at = ?
                 WHERE id = ?
                """,
                (JobStatus.SUCCEEDED.value, body, now, now, job_id),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(row)

    def nack(self, job_id: int, lease_token: str, error: str, *, retry: bool = True) -> Job:
        """Record a failed attempt.

        The job is rescheduled with exponential backoff while attempts remain.
        It is dead-lettered when ``retry`` is False or when no attempts are left.

        Raises:
            LeaseLostError: If the lease expired or belongs to another token.
        """
        with self._transaction() as conn:
            now = self._now()
            row = self._require_live_lease(conn, job_id, lease_token, now)
            message = truncate_error(error)
            if not retry or row["attempts"] >= row["max_attempts"]:
                conn.execute(
                    """
                    UPDATE jobs
                       SET status = ?, last_error = ?, lease_owner = NULL, lease_token = NULL,
                           lease_expires_at = NULL, completed_at = ?, updated_at = ?
                     WHERE id = ?
                    """,
                    (JobStatus.DEAD.value, message, now, now, job_id),
                )
                logger.warning("job %s dead-lettered after %s attempt(s)", job_id, row["attempts"])
            else:
                delay = self.backoff_delay(row["attempts"])
                conn.execute(
                    """
                    UPDATE jobs
                       SET status = ?, last_error = ?, available_at = ?, lease_owner = NULL,
                           lease_token = NULL, lease_expires_at = NULL, updated_at = ?
                     WHERE id = ?
                    """,
                    (JobStatus.FAILED.value, message, now + delay, now, job_id),
                )
                logger.info("job %s failed attempt %s, retry in %.2fs", job_id, row["attempts"], delay)
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(updated)

    def backoff_delay(self, attempts: int) -> float:
        """Seconds to wait before the retry that follows ``attempts`` failed attempts."""
        if attempts < 1:
            return 0.0
        exponent = min(attempts - 1, 60)
        return min(self._backoff_max, self._backoff_base * (2**exponent))

    def requeue_expired(self) -> int:
        """Reclaim leases whose expiry has passed.

        Jobs with attempts left return to ``queued``. Jobs with no attempts
        left are dead-lettered.

        Returns:
            The number of leases reclaimed.
        """
        with self._transaction() as conn:
            return self._requeue_expired_locked(conn, self._now())

    def revive_dead(self, job_id: int, *, max_attempts: int | None = None) -> Job:
        """Move a dead job back to ``queued`` with its attempt counter reset.

        Raises:
            JobQueueError: If the job does not exist or is not dead.
        """
        if max_attempts is not None and max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        with self._transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise JobQueueError(f"job {job_id} does not exist")
            if row["status"] != JobStatus.DEAD.value:
                raise JobQueueError(f"job {job_id} is {row['status']}, not dead")
            now = self._now()
            conn.execute(
                """
                UPDATE jobs
                   SET status = ?, attempts = 0, max_attempts = ?, available_at = ?,
                       completed_at = NULL, updated_at = ?
                 WHERE id = ?
                """,
                (
                    JobStatus.QUEUED.value,
                    max_attempts if max_attempts is not None else row["max_attempts"],
                    now,
                    now,
                    job_id,
                ),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(updated)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def get(self, job_id: int) -> Job | None:
        """Return the job with ``job_id``, or None."""
        with self._lock:
            self._ensure_open()
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row is not None else None

    def list_jobs(
        self,
        *,
        status: JobStatus | None = None,
        job_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Job]:
        """List jobs ordered by id, optionally filtered by status and type.

        Raises:
            ValueError: If ``limit`` is outside 1-1000 or ``offset`` is negative.
        """
        if not 1 <= limit <= _MAX_LIST_LIMIT:
            raise ValueError(f"limit must be between 1 and {_MAX_LIST_LIMIT}")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        where, params = self._filters(status, job_type)
        sql = f"SELECT * FROM jobs {where} ORDER BY id LIMIT ? OFFSET ?"
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(sql, [*params, limit, offset]).fetchall()
        return [_row_to_job(row) for row in rows]

    def count(self, *, status: JobStatus | None = None, job_type: str | None = None) -> int:
        """Count jobs matching the optional filters."""
        where, params = self._filters(status, job_type)
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(f"SELECT COUNT(*) AS n FROM jobs {where}", params).fetchone()
        return int(row["n"])

    def counts_by_status(self) -> dict[JobStatus, int]:
        """Return a count for every status, including zeros."""
        result: dict[JobStatus, int] = {status: 0 for status in JobStatus}
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
        for row in rows:
            result[JobStatus(row["status"])] = int(row["n"])
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _filters(status: JobStatus | None, job_type: str | None) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(JobStatus(status).value)
        if job_type is not None:
            clauses.append("job_type = ?")
            params.append(validate_job_type(job_type))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def _require_live_lease(
        self,
        conn: sqlite3.Connection,
        job_id: int,
        lease_token: str,
        now: float,
    ) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise LeaseLostError(f"job {job_id} does not exist")
        if row["status"] != JobStatus.LEASED.value or row["lease_token"] != lease_token:
            raise LeaseLostError(f"job {job_id} is not leased under this token")
        expires = row["lease_expires_at"]
        if expires is None or expires <= now:
            raise LeaseLostError(f"lease on job {job_id} has expired")
        return row

    def _requeue_expired_locked(self, conn: sqlite3.Connection, now: float) -> int:
        cursor = conn.execute(
            """
            UPDATE jobs
               SET status = CASE WHEN attempts >= max_attempts THEN ? ELSE ? END,
                   completed_at = CASE WHEN attempts >= max_attempts THEN ? ELSE NULL END,
                   available_at = ?,
                   last_error = ?,
                   lease_owner = NULL,
                   lease_token = NULL,
                   lease_expires_at = NULL,
                   updated_at = ?
             WHERE status = ? AND lease_expires_at <= ?
            """,
            (
                JobStatus.DEAD.value,
                JobStatus.QUEUED.value,
                now,
                now,
                _LEASE_EXPIRED_MESSAGE,
                now,
                JobStatus.LEASED.value,
                now,
            ),
        )
        reclaimed = cursor.rowcount
        if reclaimed:
            logger.info("reclaimed %d expired lease(s)", reclaimed)
        return reclaimed


def _row_to_job(row: sqlite3.Row) -> Job:
    payload = json.loads(row["payload"]) if row["payload"] else {}
    result = json.loads(row["result"]) if row["result"] is not None else None
    return Job(
        id=int(row["id"]),
        job_type=row["job_type"],
        payload=payload,
        status=JobStatus(row["status"]),
        priority=int(row["priority"]),
        attempts=int(row["attempts"]),
        max_attempts=int(row["max_attempts"]),
        available_at=float(row["available_at"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        idempotency_key=row["idempotency_key"],
        lease_owner=row["lease_owner"],
        lease_token=row["lease_token"],
        lease_expires_at=row["lease_expires_at"],
        last_error=row["last_error"],
        result=result,
        completed_at=row["completed_at"],
    )
