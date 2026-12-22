"""Tests for backend.jobs: the SQLite queue, leases, retries, dead-lettering and the worker."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from backend.jobs import (
    Job,
    JobQueue,
    JobQueueError,
    JobStatus,
    LeaseLostError,
    PermanentJobError,
    HandlerRegistry,
    Worker,
    describe_exception,
    truncate_error,
    validate_idempotency_key,
    validate_job_type,
)
from backend.jobs.models import MAX_ERROR_CHARS


class FakeClock:
    """Deterministic clock that only moves when the test advances it."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture()
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture()
def queue(clock: FakeClock):
    q = JobQueue(
        ":memory:",
        clock=clock,
        visibility_timeout=10.0,
        backoff_base=2.0,
        backoff_max=60.0,
        default_max_attempts=3,
    )
    yield q
    q.close()


# ---------------------------------------------------------------------------
# Enqueue, priority and idempotency
# ---------------------------------------------------------------------------


def test_enqueue_stores_payload_and_defaults(queue: JobQueue):
    job = queue.enqueue("extract", {"pages": 3, "lang": "en"})
    assert job.status is JobStatus.QUEUED
    assert job.payload == {"pages": 3, "lang": "en"}
    assert job.attempts == 0
    assert job.max_attempts == 3
    assert job.lease_token is None
    assert queue.get(job.id) == job


def test_leases_follow_priority_then_fifo(queue: JobQueue):
    low_first = queue.enqueue("t", {"n": 1}, priority=0)
    high = queue.enqueue("t", {"n": 2}, priority=5)
    low_second = queue.enqueue("t", {"n": 3}, priority=0)
    order = []
    for _ in range(3):
        leased = queue.lease("w", job_types=["t"])
        order.append(leased.id)
        queue.ack(leased.id, leased.lease_token)
    assert order == [high.id, low_first.id, low_second.id]


def test_delayed_jobs_are_not_leased_until_available(queue: JobQueue, clock: FakeClock):
    job = queue.enqueue("t", {}, delay=30)
    assert queue.lease("w") is None
    clock.advance(30)
    leased = queue.lease("w")
    assert leased is not None and leased.id == job.id


def test_idempotency_key_returns_the_original_job(queue: JobQueue):
    first = queue.enqueue("ingest", {"doc": "A"}, idempotency_key="doc-A")
    second = queue.enqueue("ingest", {"doc": "B"}, idempotency_key="doc-A")
    assert second.id == first.id
    assert second.payload == {"doc": "A"}
    assert queue.count() == 1


def test_different_idempotency_keys_create_separate_jobs(queue: JobQueue):
    a = queue.enqueue("ingest", {}, idempotency_key="one")
    b = queue.enqueue("ingest", {}, idempotency_key="two")
    assert a.id != b.id
    assert queue.count() == 2


def test_idempotent_enqueue_survives_a_completed_job(queue: JobQueue):
    job = queue.enqueue("ingest", {}, idempotency_key="once")
    leased = queue.lease("w")
    queue.ack(leased.id, leased.lease_token, result={"ok": True})
    again = queue.enqueue("ingest", {}, idempotency_key="once")
    assert again.id == job.id
    assert again.status is JobStatus.SUCCEEDED


@pytest.mark.parametrize("bad_type", ["", "has space", "x" * 101, "bad/slash", None])
def test_invalid_job_types_are_rejected(queue: JobQueue, bad_type):
    with pytest.raises(ValueError):
        queue.enqueue(bad_type, {})


def test_invalid_idempotency_keys_are_rejected(queue: JobQueue):
    with pytest.raises(ValueError):
        queue.enqueue("t", {}, idempotency_key="   ")
    with pytest.raises(ValueError):
        queue.enqueue("t", {}, idempotency_key="line\nbreak")
    with pytest.raises(ValueError):
        queue.enqueue("t", {}, idempotency_key="k" * 201)


def test_non_serialisable_payload_is_rejected(queue: JobQueue):
    with pytest.raises(ValueError):
        queue.enqueue("t", {"when": object()})


def test_validation_helpers():
    assert validate_job_type(" ocr.page:v2 ") == "ocr.page:v2"
    assert validate_idempotency_key(None) is None
    assert validate_idempotency_key(" abc ") == "abc"
    assert truncate_error("short") == "short"
    long_message = "e" * (MAX_ERROR_CHARS + 50)
    truncated = truncate_error(long_message)
    assert len(truncated) == MAX_ERROR_CHARS and truncated.endswith("[truncated]")
    assert describe_exception(ValueError("bad")) == "ValueError: bad"
    assert describe_exception(KeyError()) == "KeyError"


def test_constructor_validates_settings():
    with pytest.raises(ValueError):
        JobQueue(":memory:", visibility_timeout=0)
    with pytest.raises(ValueError):
        JobQueue(":memory:", backoff_base=5, backoff_max=1)
    with pytest.raises(ValueError):
        JobQueue(":memory:", default_max_attempts=0)


# ---------------------------------------------------------------------------
# Leases, acknowledgement and expiry
# ---------------------------------------------------------------------------


def test_lease_hands_out_a_token_and_counts_the_attempt(queue: JobQueue):
    queue.enqueue("t", {})
    leased = queue.lease("worker-1", job_types=["t"])
    assert leased.status is JobStatus.LEASED
    assert leased.lease_owner == "worker-1"
    assert leased.lease_token
    assert leased.attempts == 1
    assert queue.lease("worker-2", job_types=["t"]) is None


def test_lease_filters_by_job_type(queue: JobQueue):
    queue.enqueue("email", {})
    report = queue.enqueue("report", {})
    leased = queue.lease("w", job_types=["report"])
    assert leased.id == report.id
    assert queue.lease("w", job_types=[]) is None


def test_ack_records_result_and_rejects_stale_tokens(queue: JobQueue):
    queue.enqueue("t", {})
    leased = queue.lease("w")
    done = queue.ack(leased.id, leased.lease_token, result={"rows": 4})
    assert done.status is JobStatus.SUCCEEDED
    assert done.result == {"rows": 4}
    assert done.completed_at is not None
    with pytest.raises(LeaseLostError):
        queue.ack(leased.id, leased.lease_token)


def test_wrong_token_cannot_ack_or_nack(queue: JobQueue):
    queue.enqueue("t", {})
    leased = queue.lease("w")
    with pytest.raises(LeaseLostError):
        queue.ack(leased.id, "not-the-token")
    with pytest.raises(LeaseLostError):
        queue.nack(leased.id, "not-the-token", "x")
    assert queue.get(leased.id).status is JobStatus.LEASED


def test_lease_expiry_requeues_the_job_for_another_worker(queue: JobQueue, clock: FakeClock):
    job = queue.enqueue("t", {"n": 1})
    first = queue.lease("worker-a")
    clock.advance(9.9)
    assert queue.requeue_expired() == 0
    clock.advance(0.2)
    assert queue.requeue_expired() == 1
    snapshot = queue.get(job.id)
    assert snapshot.status is JobStatus.QUEUED
    assert snapshot.last_error == "lease expired before the job was completed"
    second = queue.lease("worker-b")
    assert second.id == job.id
    assert second.attempts == 2
    assert second.lease_token != first.lease_token


def test_stale_worker_cannot_ack_after_its_lease_expired(queue: JobQueue, clock: FakeClock):
    queue.enqueue("t", {})
    stale = queue.lease("slow-worker")
    clock.advance(11)
    with pytest.raises(LeaseLostError):
        queue.ack(stale.id, stale.lease_token)


def test_lease_reclaims_expired_jobs_automatically(queue: JobQueue, clock: FakeClock):
    job = queue.enqueue("t", {})
    queue.lease("crashed-worker")
    clock.advance(60)
    recovered = queue.lease("healthy-worker")
    assert recovered.id == job.id
    assert recovered.lease_owner == "healthy-worker"


def test_extend_lease_keeps_a_long_running_job_alive(queue: JobQueue, clock: FakeClock):
    queue.enqueue("t", {})
    leased = queue.lease("w")
    clock.advance(8)
    new_expiry = queue.extend_lease(leased.id, leased.lease_token, 10)
    assert new_expiry == pytest.approx(clock.now + 10)
    clock.advance(8)
    assert queue.requeue_expired() == 0
    queue.ack(leased.id, leased.lease_token)
    with pytest.raises(ValueError):
        queue.extend_lease(leased.id, leased.lease_token, 0)


# ---------------------------------------------------------------------------
# Retries, backoff and dead-lettering
# ---------------------------------------------------------------------------


def test_nack_schedules_exponential_backoff(queue: JobQueue, clock: FakeClock):
    job = queue.enqueue("t", {}, max_attempts=5)
    expected_delays = [2.0, 4.0, 8.0]
    for attempt, delay in enumerate(expected_delays, start=1):
        leased = queue.lease("w")
        assert leased.attempts == attempt
        failed = queue.nack(leased.id, leased.lease_token, f"boom {attempt}")
        assert failed.status is JobStatus.FAILED
        assert failed.available_at == pytest.approx(clock.now + delay)
        assert queue.lease("w") is None
        clock.advance(delay)
    assert queue.get(job.id).last_error == "boom 3"


def test_backoff_is_capped(queue: JobQueue):
    assert queue.backoff_delay(1) == 2.0
    assert queue.backoff_delay(10) == 60.0
    assert queue.backoff_delay(0) == 0.0


def test_job_is_dead_lettered_after_max_attempts(queue: JobQueue, clock: FakeClock):
    job = queue.enqueue("t", {}, max_attempts=2)
    leased = queue.lease("w")
    queue.nack(leased.id, leased.lease_token, "first failure")
    clock.advance(10)
    leased = queue.lease("w")
    dead = queue.nack(leased.id, leased.lease_token, "second failure")
    assert dead.status is JobStatus.DEAD
    assert dead.attempts == 2
    assert dead.last_error == "second failure"
    assert dead.completed_at is not None
    clock.advance(10_000)
    assert queue.lease("w") is None
    assert queue.counts_by_status()[JobStatus.DEAD] == 1
    assert queue.get(job.id).status is JobStatus.DEAD


def test_permanent_failure_skips_remaining_retries(queue: JobQueue):
    queue.enqueue("t", {})
    leased = queue.lease("w")
    dead = queue.nack(leased.id, leased.lease_token, "bad input", retry=False)
    assert dead.status is JobStatus.DEAD
    assert dead.attempts_remaining == 2


def test_expired_lease_with_no_attempts_left_is_dead_lettered(queue: JobQueue, clock: FakeClock):
    job = queue.enqueue("t", {}, max_attempts=1)
    queue.lease("crashy")
    clock.advance(11)
    assert queue.requeue_expired() == 1
    assert queue.get(job.id).status is JobStatus.DEAD


def test_revive_dead_job_resets_attempts(queue: JobQueue, clock: FakeClock):
    job = queue.enqueue("t", {}, max_attempts=1)
    leased = queue.lease("w")
    queue.nack(leased.id, leased.lease_token, "gone")
    revived = queue.revive_dead(job.id, max_attempts=2)
    assert revived.status is JobStatus.QUEUED
    assert revived.attempts == 0
    assert revived.max_attempts == 2
    assert queue.lease("w").id == job.id


def test_revive_rejects_jobs_that_are_not_dead(queue: JobQueue):
    job = queue.enqueue("t", {})
    with pytest.raises(JobQueueError):
        queue.revive_dead(job.id)
    with pytest.raises(JobQueueError):
        queue.revive_dead(9999)


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------


def test_counts_include_every_status_even_when_zero(queue: JobQueue):
    counts = queue.counts_by_status()
    assert set(counts) == set(JobStatus)
    assert all(value == 0 for value in counts.values())
    queue.enqueue("a", {})
    queue.enqueue("b", {})
    assert queue.count(job_type="a") == 1
    assert queue.count(status=JobStatus.QUEUED) == 2


def test_list_jobs_filters_and_paginates(queue: JobQueue):
    ids = [queue.enqueue("a", {"i": i}).id for i in range(5)]
    queue.enqueue("b", {})
    page = queue.list_jobs(job_type="a", limit=2, offset=2)
    assert [job.id for job in page] == ids[2:4]
    assert all(isinstance(job, Job) for job in page)
    with pytest.raises(ValueError):
        queue.list_jobs(limit=0)
    with pytest.raises(ValueError):
        queue.list_jobs(offset=-1)


def test_closed_queue_rejects_operations(clock: FakeClock):
    q = JobQueue(":memory:", clock=clock)
    q.close()
    with pytest.raises(JobQueueError):
        q.enqueue("t", {})


def test_file_backed_queue_is_durable_across_reopen(tmp_path: Path, clock: FakeClock):
    db_path = tmp_path / "jobs.sqlite3"
    first = JobQueue(db_path, clock=clock)
    job = first.enqueue("t", {"k": "v"}, idempotency_key="durable")
    first.close()
    second = JobQueue(db_path, clock=clock)
    try:
        assert second.get(job.id).payload == {"k": "v"}
        assert second.enqueue("t", {}, idempotency_key="durable").id == job.id
    finally:
        second.close()


def test_concurrent_lessees_never_receive_the_same_job(tmp_path: Path):
    db_path = tmp_path / "race.sqlite3"
    seeder = JobQueue(db_path, visibility_timeout=120)
    total = 120
    for index in range(total):
        seeder.enqueue("t", {"n": index})
    seeder.close()

    leasers = [JobQueue(db_path, visibility_timeout=120) for _ in range(4)]
    claimed: list[int] = []
    claimed_lock = threading.Lock()

    def drain(q: JobQueue, name: str) -> None:
        while True:
            job = q.lease(name, job_types=["t"])
            if job is None:
                return
            with claimed_lock:
                claimed.append(job.id)
            q.ack(job.id, job.lease_token)

    threads = [threading.Thread(target=drain, args=(q, f"w{i}")) for i, q in enumerate(leasers)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert not any(thread.is_alive() for thread in threads)
    finally:
        for q in leasers:
            q.close()
    assert len(claimed) == total
    assert len(set(claimed)) == total


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def make_registry() -> HandlerRegistry:
    registry = HandlerRegistry()
    registry.register("echo", lambda job: {"echo": job.payload})

    @registry.handler("explode")
    def explode(job: Job) -> None:
        raise RuntimeError(f"boom for {job.payload['n']}")

    def reject(job: Job) -> None:
        raise PermanentJobError("payload is not supported")

    registry.register("reject", reject)
    return registry


def test_registry_registration_rules():
    registry = HandlerRegistry()
    registry.register("a", lambda job: None)
    with pytest.raises(ValueError):
        registry.register("a", lambda job: None)
    registry.register("a", lambda job: 1, replace=True)
    with pytest.raises(TypeError):
        registry.register("b", "not callable")  # type: ignore[arg-type]
    assert "a" in registry and len(registry) == 1
    assert registry.job_types() == ["a"]
    assert registry.get("missing") is None


def test_run_once_success_stores_result(queue: JobQueue):
    queue.enqueue("echo", {"x": 1})
    worker = Worker(queue, make_registry(), worker_id="w-1", max_workers=2)
    try:
        outcome = worker.run_once()
    finally:
        worker.close()
    assert outcome.status is JobStatus.SUCCEEDED
    assert outcome.result == {"echo": {"x": 1}}
    assert queue.counts_by_status()[JobStatus.SUCCEEDED] == 1
    assert worker.stats()["succeeded"] == 1


def test_run_once_returns_none_when_nothing_matches(queue: JobQueue):
    queue.enqueue("unregistered", {})
    worker = Worker(queue, make_registry())
    try:
        assert worker.run_once() is None
    finally:
        worker.close()
    assert queue.get(1).status is JobStatus.QUEUED


def test_handler_error_is_recorded_and_retried(queue: JobQueue, clock: FakeClock):
    queue.enqueue("explode", {"n": 7}, max_attempts=3)
    worker = Worker(queue, make_registry())
    try:
        outcome = worker.run_once()
    finally:
        worker.close()
    assert outcome.status is JobStatus.FAILED
    assert outcome.error == "RuntimeError: boom for 7"
    job = queue.get(1)
    assert job.last_error == "RuntimeError: boom for 7"
    assert job.available_at > clock.now


def test_permanent_error_dead_letters_immediately(queue: JobQueue):
    queue.enqueue("reject", {})
    worker = Worker(queue, make_registry())
    try:
        outcome = worker.run_once()
    finally:
        worker.close()
    assert outcome.status is JobStatus.DEAD
    assert worker.stats()["dead"] == 1


def test_drain_processes_until_idle_and_reports_stats(queue: JobQueue):
    for index in range(4):
        queue.enqueue("echo", {"n": index})
    queue.enqueue("explode", {"n": 99})
    worker = Worker(queue, make_registry(), max_workers=2)
    try:
        outcomes = worker.drain()
    finally:
        worker.close()
    assert len(outcomes) == 5
    counts = worker.stats()
    assert counts["succeeded"] == 4
    assert counts["failed"] == 1
    assert counts["processed"] == 5


def test_drain_respects_max_jobs(queue: JobQueue):
    for index in range(5):
        queue.enqueue("echo", {"n": index})
    worker = Worker(queue, make_registry())
    try:
        assert len(worker.drain(max_jobs=2)) == 2
    finally:
        worker.close()
    assert queue.count(status=JobStatus.QUEUED) == 3


def test_lease_lost_during_handler_is_reported_not_recorded(queue: JobQueue, clock: FakeClock):
    registry = HandlerRegistry()

    def slow(job: Job) -> str:
        clock.advance(60)  # outlive the 10 second visibility timeout
        return "done"

    registry.register("slow", slow)
    queue.enqueue("slow", {})
    worker = Worker(queue, registry)
    try:
        outcome = worker.run_once()
    finally:
        worker.close()
    assert outcome.status is None
    assert worker.stats()["lease_lost"] == 1
    # Reclamation is lazy: the row stays leased until something requeues it.
    assert queue.get(1).status is JobStatus.LEASED
    assert queue.requeue_expired() == 1
    assert queue.get(1).status is JobStatus.QUEUED


def test_background_worker_respects_concurrency_bound(queue: JobQueue):
    registry = HandlerRegistry()
    state = {"running": 0, "peak": 0}
    state_lock = threading.Lock()

    def tracked(job: Job) -> int:
        with state_lock:
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
        time.sleep(0.02)
        with state_lock:
            state["running"] -= 1
        return job.payload["n"]

    registry.register("tracked", tracked)
    for index in range(15):
        queue.enqueue("tracked", {"n": index})
    worker = Worker(queue, registry, max_workers=3, poll_interval=0.01)
    worker.start()
    try:
        deadline = time.monotonic() + 15
        while queue.count(status=JobStatus.SUCCEEDED) < 15 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert worker.is_running
    finally:
        clean = worker.stop(timeout=10)
        worker.close(timeout=10)
    assert clean
    assert queue.count(status=JobStatus.SUCCEEDED) == 15
    assert 1 <= state["peak"] <= 3
    assert worker.stats()["succeeded"] == 15


def test_stop_is_graceful_and_idle_stop_is_fast(queue: JobQueue):
    worker = Worker(queue, make_registry(), poll_interval=0.01)
    worker.start()
    started = time.monotonic()
    assert worker.stop(timeout=5) is True
    assert time.monotonic() - started < 5
    assert not worker.is_running
    worker.close()


def test_closed_worker_refuses_to_run(queue: JobQueue):
    worker = Worker(queue, make_registry())
    worker.close()
    with pytest.raises(RuntimeError):
        worker.run_once()
    with pytest.raises(RuntimeError):
        worker.start()


def test_worker_constructor_validation(queue: JobQueue):
    with pytest.raises(ValueError):
        Worker(queue, make_registry(), max_workers=0)
    with pytest.raises(ValueError):
        Worker(queue, make_registry(), poll_interval=-1)
