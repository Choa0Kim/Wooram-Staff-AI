"""Tests for the user-written OCR worker functions (app/ocr_worker.py, D-034).

They run against fakeredis, an in-memory Redis, so no server is needed.
Before the functions are implemented every test fails with NotImplementedError;
the bonus recover_orphans tests are skipped until it is implemented.
"""
import json
import unittest

import fakeredis

from app import ocr_worker
from app.ocr_queue import (
    BACKOFF_BASE_MS,
    DEAD_KEY,
    DELAYED_KEY,
    MAX_ATTEMPTS,
    MAX_RECOVERIES,
    PROCESSING_KEY,
    QUEUE_KEY,
    customer_documents_key,
    enqueue_job,
    get_job,
    job_key,
    result_key,
)

T0 = 1_000_000  # a fixed "now" in epoch ms
SHA_A = "a" * 64
SHA_B = "b" * 64


class Clock:
    """A clock the test moves by hand."""

    def __init__(self, start: int = T0) -> None:
        self.now = start

    def __call__(self) -> int:
        return self.now


class RecordingProcessor:
    name = "recording"

    def __init__(self, failures: int = 0) -> None:
        self.calls: list[str] = []
        self.failures = failures

    def run(self, job: dict) -> dict:
        self.calls.append(job["job_id"])
        if len(self.calls) <= self.failures:
            raise RuntimeError(f"temporary failure {len(self.calls)}")
        return {"engine": "recording", "job_id": job["job_id"]}


class AlwaysFailingProcessor:
    name = "always-failing"

    def run(self, job: dict) -> dict:
        raise RuntimeError("permanent failure")


def new_redis():
    return fakeredis.FakeRedis(decode_responses=True)


def add_job(r, job_id: str, sha256: str = SHA_A, now: int = T0) -> None:
    enqueue_job(r, job_id=job_id, customer_id="C001", document_path=f"/tmp/{job_id}.pdf", sha256=sha256, now=now)


class ClaimJobTest(unittest.TestCase):
    def test_claim_moves_the_oldest_job_to_processing(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        add_job(r, "job2")
        self.assertEqual(ocr_worker.claim_job(r, timeout_s=0.1), "job1")
        self.assertEqual(r.lrange(QUEUE_KEY, 0, -1), ["job2"])
        self.assertEqual(r.lrange(PROCESSING_KEY, 0, -1), ["job1"])

    def test_claim_returns_none_when_the_queue_is_empty(self) -> None:
        r = new_redis()
        self.assertIsNone(ocr_worker.claim_job(r, timeout_s=0.05))
        self.assertEqual(r.lrange(PROCESSING_KEY, 0, -1), [])


class HandleFailureTest(unittest.TestCase):
    def test_failures_retry_until_max_attempts_then_go_to_dead_letter(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        statuses = []
        for _ in range(MAX_ATTEMPTS):
            r.lpush(PROCESSING_KEY, "job1")  # as if a worker had claimed it
            statuses.append(ocr_worker.handle_failure(r, "job1", "boom", T0))
            r.zrem(DELAYED_KEY, "job1")
        self.assertEqual(statuses, ["retry_scheduled"] * (MAX_ATTEMPTS - 1) + ["failed"])
        job = get_job(r, "job1")
        self.assertEqual(job["attempts"], MAX_ATTEMPTS)
        self.assertEqual(job["last_error"], "boom")
        self.assertEqual(r.lrange(DEAD_KEY, 0, -1), ["job1"])
        self.assertEqual(r.lrange(PROCESSING_KEY, 0, -1), [])

    def test_retry_wait_doubles_each_time(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        r.lpush(PROCESSING_KEY, "job1")
        ocr_worker.handle_failure(r, "job1", "boom", T0)
        self.assertEqual(r.zscore(DELAYED_KEY, "job1"), T0 + BACKOFF_BASE_MS)
        self.assertEqual(get_job(r, "job1")["next_attempt_at"], T0 + BACKOFF_BASE_MS)
        r.lpush(PROCESSING_KEY, "job1")
        ocr_worker.handle_failure(r, "job1", "boom", T0 + 5000)
        self.assertEqual(r.zscore(DELAYED_KEY, "job1"), T0 + 5000 + 2 * BACKOFF_BASE_MS)


class ProcessOneTest(unittest.TestCase):
    def test_returns_none_when_the_queue_is_empty(self) -> None:
        self.assertIsNone(ocr_worker.process_one(new_redis(), RecordingProcessor(), timeout_s=0.05))

    def test_success_marks_the_job_succeeded_and_clears_processing(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        clock = Clock(T0 + 250)
        processor = RecordingProcessor()
        self.assertEqual(ocr_worker.process_one(r, processor, timeout_s=0.1, clock=clock), "job1")
        job = get_job(r, "job1")
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["started_at"], T0 + 250)
        self.assertEqual(job["finished_at"], T0 + 250)
        self.assertEqual(job["result"], {"engine": "recording", "job_id": "job1"})
        self.assertEqual(json.loads(r.get(result_key(SHA_A, "recording"))), {"engine": "recording", "job_id": "job1"})
        self.assertEqual(processor.calls, ["job1"])
        self.assertEqual(r.lrange(PROCESSING_KEY, 0, -1), [])
        self.assertEqual(r.lrange(QUEUE_KEY, 0, -1), [])

    def test_the_same_document_is_processed_only_once(self) -> None:
        r = new_redis()
        add_job(r, "job1", sha256=SHA_A)
        add_job(r, "job2", sha256=SHA_A)  # same file uploaded twice
        add_job(r, "job3", sha256=SHA_B)
        processor = RecordingProcessor()
        for _ in range(3):
            ocr_worker.process_one(r, processor, timeout_s=0.1)
        self.assertEqual(processor.calls, ["job1", "job3"])
        self.assertEqual(get_job(r, "job2")["status"], "succeeded")
        self.assertEqual(get_job(r, "job2")["result"], get_job(r, "job1")["result"])

    def test_a_result_cached_by_another_engine_version_is_not_reused(self) -> None:
        r = new_redis()
        add_job(r, "job1", sha256=SHA_A)
        old = RecordingProcessor()
        old.version = "engine-v1"
        ocr_worker.process_one(r, old, timeout_s=0.1)
        add_job(r, "job2", sha256=SHA_A)  # the same file after the engine changed
        new = RecordingProcessor()
        new.version = "engine-v2"
        ocr_worker.process_one(r, new, timeout_s=0.1)
        self.assertEqual(new.calls, ["job2"])  # processed again, not served the v1 result
        self.assertEqual(get_job(r, "job2")["result"], {"engine": "recording", "job_id": "job2"})

    def test_success_is_listed_under_the_customer_by_upload_time(self) -> None:
        r = new_redis()
        add_job(r, "job1", now=T0 + 10)
        add_job(r, "job2", sha256=SHA_B, now=T0 + 20)
        for _ in range(2):
            ocr_worker.process_one(r, RecordingProcessor(), timeout_s=0.1)
        self.assertEqual(r.zrange(customer_documents_key("C001"), 0, -1, withscores=True),
                         [("job1", T0 + 10), ("job2", T0 + 20)])

    def test_a_failed_job_is_not_listed_under_the_customer(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        ocr_worker.process_one(r, AlwaysFailingProcessor(), timeout_s=0.1, clock=Clock(T0))
        self.assertEqual(r.zcard(customer_documents_key("C001")), 0)

    def test_a_failure_is_handed_to_handle_failure(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        ocr_worker.process_one(r, AlwaysFailingProcessor(), timeout_s=0.1, clock=Clock(T0))
        job = get_job(r, "job1")
        self.assertEqual(job["status"], "retry_scheduled")
        self.assertEqual(job["attempts"], 1)
        self.assertEqual(job["last_error"], "permanent failure")
        self.assertEqual(r.zscore(DELAYED_KEY, "job1"), T0 + BACKOFF_BASE_MS)
        self.assertEqual(r.lrange(PROCESSING_KEY, 0, -1), [])


class PromoteDueRetriesTest(unittest.TestCase):
    def test_only_jobs_whose_time_has_come_are_promoted(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        add_job(r, "job2")
        r.delete(QUEUE_KEY)
        r.zadd(DELAYED_KEY, {"job1": T0 + 100, "job2": T0 + 200})
        r.hset(job_key("job1"), "status", "retry_scheduled")
        self.assertEqual(ocr_worker.promote_due_retries(r, T0 + 150), 1)
        self.assertEqual(r.lrange(QUEUE_KEY, 0, -1), ["job1"])
        self.assertEqual(get_job(r, "job1")["status"], "queued")
        self.assertEqual(r.zrange(DELAYED_KEY, 0, -1), ["job2"])

    def test_nothing_due_promotes_nothing(self) -> None:
        r = new_redis()
        r.zadd(DELAYED_KEY, {"job1": T0 + 100})
        self.assertEqual(ocr_worker.promote_due_retries(r, T0), 0)
        self.assertEqual(r.lrange(QUEUE_KEY, 0, -1), [])


class EndToEndRetryTest(unittest.TestCase):
    def test_a_temporary_failure_succeeds_on_retry(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        clock = Clock(T0)
        processor = RecordingProcessor(failures=1)
        ocr_worker.process_one(r, processor, timeout_s=0.1, clock=clock)  # fails, retry in 1s
        clock.now = T0 + BACKOFF_BASE_MS - 1
        self.assertEqual(ocr_worker.promote_due_retries(r, clock()), 0)  # not yet
        clock.now = T0 + BACKOFF_BASE_MS
        self.assertEqual(ocr_worker.promote_due_retries(r, clock()), 1)
        ocr_worker.process_one(r, processor, timeout_s=0.1, clock=clock)  # succeeds
        job = get_job(r, "job1")
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["attempts"], 1)
        self.assertEqual(processor.calls, ["job1", "job1"])

    def test_a_permanent_failure_ends_in_the_dead_letter_queue(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        clock = Clock(T0)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            ocr_worker.process_one(r, AlwaysFailingProcessor(), timeout_s=0.1, clock=clock)
            if attempt < MAX_ATTEMPTS:
                clock.now = int(r.zscore(DELAYED_KEY, "job1"))
                ocr_worker.promote_due_retries(r, clock())
        job = get_job(r, "job1")
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["attempts"], MAX_ATTEMPTS)
        self.assertEqual(r.lrange(DEAD_KEY, 0, -1), ["job1"])
        self.assertEqual(r.zcard(DELAYED_KEY), 0)
        self.assertEqual(r.llen(QUEUE_KEY), 0)
        self.assertEqual(r.llen(PROCESSING_KEY), 0)


class RecoverOrphansBonusTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            ocr_worker.recover_orphans(new_redis(), T0)
        except NotImplementedError:
            self.skipTest("보너스 recover_orphans 미구현")

    def test_a_stale_processing_job_returns_to_the_queue(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        r.lmove(QUEUE_KEY, PROCESSING_KEY, "RIGHT", "LEFT")
        r.hset(job_key("job1"), mapping={"status": "running", "started_at": T0 - 61_000})
        self.assertEqual(ocr_worker.recover_orphans(r, T0, visibility_timeout_ms=60_000), 1)
        self.assertEqual(r.lrange(QUEUE_KEY, 0, -1), ["job1"])
        self.assertEqual(r.lrange(PROCESSING_KEY, 0, -1), [])
        self.assertEqual(get_job(r, "job1")["status"], "queued")

    def test_a_job_that_keeps_killing_workers_is_isolated_in_the_dead_letter_queue(self) -> None:
        r = new_redis()
        add_job(r, "poison")
        outcomes = []
        for _ in range(MAX_RECOVERIES):
            r.lmove(QUEUE_KEY, PROCESSING_KEY, "RIGHT", "LEFT")  # a worker claims it ...
            r.hset(job_key("poison"), mapping={"status": "running", "started_at": T0 - 61_000})  # ... and dies
            ocr_worker.recover_orphans(r, T0, visibility_timeout_ms=60_000)
            outcomes.append((get_job(r, "poison")["status"], r.llen(QUEUE_KEY)))
        self.assertEqual(outcomes, [("queued", 1)] * (MAX_RECOVERIES - 1) + [("failed", 0)])
        job = get_job(r, "poison")
        self.assertEqual(job["recoveries"], MAX_RECOVERIES)
        self.assertIn("poison", job["last_error"])
        self.assertEqual(job["attempts"], 0)  # processing never failed; the worker died
        self.assertEqual(r.lrange(DEAD_KEY, 0, -1), ["poison"])
        self.assertEqual(r.llen(PROCESSING_KEY), 0)

    def test_a_recent_processing_job_is_left_alone(self) -> None:
        r = new_redis()
        add_job(r, "job1")
        r.lmove(QUEUE_KEY, PROCESSING_KEY, "RIGHT", "LEFT")
        r.hset(job_key("job1"), mapping={"status": "running", "started_at": T0 - 1_000})
        self.assertEqual(ocr_worker.recover_orphans(r, T0, visibility_timeout_ms=60_000), 0)
        self.assertEqual(r.lrange(PROCESSING_KEY, 0, -1), ["job1"])


if __name__ == "__main__":
    unittest.main()
