"""Redis key layout and shared helpers for the OCR job queue (D-034).

The queue is built directly on Redis data structures so each operational idea is
visible in code:

| key                   | type   | meaning                                                         |
| --------------------- | ------ | --------------------------------------------------------------- |
| ocr:queue             | list   | job ids waiting; LPUSH adds, so the oldest is at the RIGHT end  |
| ocr:processing        | list   | job ids a worker has claimed and not finished yet               |
| ocr:delayed           | zset   | job ids waiting for a retry; score = epoch ms it may run again  |
| ocr:dead              | list   | job ids that failed MAX_ATTEMPTS times (dead letter queue)      |
| ocr:job:{id}          | hash   | the job record, fields listed in JOB_FIELDS                     |
| ocr:result:{sha256}   | string | JSON result for a document content hash (idempotency)           |

Times are integer epoch milliseconds so tests can pass a fixed clock.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

QUEUE_KEY = "ocr:queue"
PROCESSING_KEY = "ocr:processing"
DELAYED_KEY = "ocr:delayed"
DEAD_KEY = "ocr:dead"

MAX_ATTEMPTS = 3  # total tries per job, including the first
BACKOFF_BASE_MS = 1000  # retry waits: 1s after the 1st failure, 2s after the 2nd, ...
# A job "processing" longer than this is treated as orphaned; must exceed the longest real job.
VISIBILITY_TIMEOUT_MS = int(os.getenv("OCR_VISIBILITY_TIMEOUT_MS", "60000"))

JOB_STATUSES = ("queued", "running", "succeeded", "retry_scheduled", "failed")
JOB_FIELDS = (
    "job_id",
    "customer_id",
    "document_path",
    "sha256",
    "status",
    "attempts",
    "created_at",
    "started_at",
    "finished_at",
    "next_attempt_at",
    "last_error",
    "result",
)


def job_key(job_id: str) -> str:
    return f"ocr:job:{job_id}"


def result_key(sha256: str) -> str:
    return f"ocr:result:{sha256}"


def now_ms() -> int:
    return int(time.time() * 1000)


def get_redis():
    """Redis client from REDIS_URL. decode_responses=True makes every value a str."""
    import redis

    return redis.Redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"), decode_responses=True)


def enqueue_job(r, *, job_id: str, customer_id: str, document_path: str, sha256: str, now: int) -> int:
    """Create the job record and push the id onto the queue in one transaction. Returns the queue length."""
    pipe = r.pipeline(transaction=True)
    pipe.hset(
        job_key(job_id),
        mapping={
            "job_id": job_id,
            "customer_id": customer_id,
            "document_path": document_path,
            "sha256": sha256,
            "status": "queued",
            "attempts": 0,
            "created_at": now,
        },
    )
    pipe.lpush(QUEUE_KEY, job_id)
    _, queue_length = pipe.execute()
    return int(queue_length)


def get_job(r, job_id: str) -> dict[str, Any] | None:
    """The job record with numbers and the JSON result decoded, or None if unknown."""
    raw = r.hgetall(job_key(job_id))
    if not raw:
        return None
    job: dict[str, Any] = dict(raw)
    for name in ("attempts", "created_at", "started_at", "finished_at", "next_attempt_at"):
        if job.get(name) not in (None, ""):
            job[name] = int(job[name])
    if job.get("result"):
        job["result"] = json.loads(job["result"])
    return job


def queue_depth(r) -> dict[str, int]:
    counts = {
        "queued": int(r.llen(QUEUE_KEY)),
        "processing": int(r.llen(PROCESSING_KEY)),
        "retry_scheduled": int(r.zcard(DELAYED_KEY)),
        "dead": int(r.llen(DEAD_KEY)),
    }
    counts["backlog"] = counts["queued"] + counts["processing"] + counts["retry_scheduled"]
    return counts
