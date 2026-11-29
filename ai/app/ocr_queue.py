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
| ocr:result:{engine}:{sha256} | string | JSON result per engine version and content hash (idempotency, D-036) |
| ocr:customer:{id}:succeeded | zset | succeeded job ids of one customer; score = created_at (D-036) |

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
MAX_RECOVERIES = 2  # a job that kills a worker this many times is isolated as a poison message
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


JOB_KEY_PREFIX = "ocr:job:"

# Lua scripts run inside Redis as one atomic step: no other command interleaves and a worker
# crash cannot leave a job half-moved (D-035). Job hash keys are built from JOB_KEY_PREFIX inside
# the script, which is fine for a single Redis node (not Redis Cluster).

PROMOTE_DUE_RETRIES_LUA = """
-- KEYS[1] delayed zset, KEYS[2] queue list; ARGV[1] now ms, ARGV[2] job key prefix
local due = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
for _, id in ipairs(due) do
  redis.call('ZREM', KEYS[1], id)
  redis.call('HSET', ARGV[2] .. id, 'status', 'queued')
  redis.call('LPUSH', KEYS[2], id)
end
return #due
"""

RECOVER_ORPHANS_LUA = """
-- KEYS[1] processing, KEYS[2] queue, KEYS[3] dead
-- ARGV[1] now ms, ARGV[2] visibility timeout ms, ARGV[3] max recoveries, ARGV[4] job key prefix
local requeued, isolated = 0, 0
for _, id in ipairs(redis.call('LRANGE', KEYS[1], 0, -1)) do
  local key = ARGV[4] .. id
  local since = redis.call('HGET', key, 'started_at')
  if not since then since = redis.call('HGET', key, 'created_at') end
  if since and (tonumber(ARGV[1]) - tonumber(since)) > tonumber(ARGV[2]) then
    if redis.call('LREM', KEYS[1], 1, id) == 1 then
      local n = redis.call('HINCRBY', key, 'recoveries', 1)
      if n >= tonumber(ARGV[3]) then
        redis.call('HSET', key, 'status', 'failed', 'finished_at', ARGV[1],
          'last_error', 'worker exited ' .. n .. ' times while processing (suspected poison message)')
        redis.call('LPUSH', KEYS[3], id)
        isolated = isolated + 1
      else
        redis.call('HSET', key, 'status', 'queued')
        redis.call('LPUSH', KEYS[2], id)
        requeued = requeued + 1
      end
    end
  end
end
return {requeued, isolated}
"""


def job_key(job_id: str) -> str:
    return f"{JOB_KEY_PREFIX}{job_id}"


def result_key(sha256: str, engine: str) -> str:
    """Cached result of one document content read by one engine version (D-036).

    The engine is part of the key so a result from an older engine (or the stub) is never served
    after the engine changes; switching versions simply misses the cache and processes again.
    """
    return f"ocr:result:{engine}:{sha256}"


def engine_tag(processor) -> str:
    """The processor's version string if it has one, else its name."""
    return str(getattr(processor, "version", None) or processor.name)


def customer_documents_key(customer_id: str) -> str:
    """Succeeded jobs of one customer, scored by upload time, so the latest upload wins (D-036)."""
    return f"ocr:customer:{customer_id}:succeeded"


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
    for name in ("attempts", "recoveries", "created_at", "started_at", "finished_at", "next_attempt_at"):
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
