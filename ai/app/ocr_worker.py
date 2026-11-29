"""OCR worker: takes jobs from the Redis queue and runs a document processor (D-034).

핵심 함수(실습용 뼈대로 만들었고, 2026-11-27 사용자 요청으로 Claude가 구현):
    1. claim_job            대기열에서 꺼내 '처리 중' 목록으로 한 번에 옮기기
    2. handle_failure       재시도 예약(지수 백오프) 또는 실패 보관함
    3. process_one          작업 1건 처리(상태 전이, 멱등성)
    4. promote_due_retries  시각이 된 재시도를 대기열로 되돌리기
    5. recover_orphans      처리 중에 죽은 worker의 작업 복구

테스트: ai/tests/test_ocr_worker.py (wooram-staff-ai 폴더에서)
    $env:PYTHONPATH='ai'; .\\ai\\.venv\\Scripts\\python.exe -m unittest tests.test_ocr_worker -v

실행: python -m app.ocr_worker  (docker-compose의 ocr-worker 서비스)

Redis 키와 상수는 app/ocr_queue.py에 있다. r는 decode_responses=True인 Redis 클라이언트라서
모든 값이 문자열로 돌아온다. 작업 정보는 get_job(r, job_id)로 읽으면 숫자와 결과가 풀려서 나온다.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

from .ocr_processor import Processor, processor_from_env
from .ocr_queue import (
    BACKOFF_BASE_MS,
    DEAD_KEY,
    DELAYED_KEY,
    JOB_KEY_PREFIX,
    MAX_ATTEMPTS,
    MAX_RECOVERIES,
    PROCESSING_KEY,
    PROMOTE_DUE_RETRIES_LUA,
    QUEUE_KEY,
    RECOVER_ORPHANS_LUA,
    VISIBILITY_TIMEOUT_MS,
    customer_documents_key,
    engine_tag,
    get_job,
    get_redis,
    job_key,
    now_ms,
    result_key,
)

logger = logging.getLogger("wooram.ocr_worker")
Clock = Callable[[], int]


def claim_job(r, timeout_s: float = 1.0) -> str | None:
    """대기열에서 가장 오래된 작업 하나를 '처리 중' 목록으로 한 번에 옮기고 job_id를 돌려준다.

    - 작업은 LPUSH로 왼쪽에 들어오므로, 가장 오래된 작업은 오른쪽(RIGHT) 끝에 있다.
    - r.blmove(원본, 대상, timeout, 원본에서 꺼낼 쪽, 대상에 넣을 쪽)을 쓴다.
      원본=QUEUE_KEY, 대상=PROCESSING_KEY. 꺼내기와 넣기가 한 명령이라,
      그 사이에 worker가 죽어도 작업이 사라지지 않는다(신뢰 대기열).
    - timeout_s 동안 작업이 없으면 None이 돌아온다. 그대로 돌려주면 된다.
    """
    return r.blmove(QUEUE_KEY, PROCESSING_KEY, timeout_s, "RIGHT", "LEFT")


def process_one(r, processor: Processor, timeout_s: float = 1.0, clock: Clock = now_ms) -> str | None:
    """작업 하나를 꺼내 처리하고, 처리한 job_id를 돌려준다(대기열이 비었으면 None).

    순서:
    1. claim_job(r, timeout_s)으로 꺼낸다. None이면 None을 돌려준다.
    2. 작업 해시 job_key(job_id)에 status="running", started_at=clock() 을 기록한다(r.hset, mapping=...).
    3. 작업 정보를 get_job으로 읽는다. 같은 엔진 버전이 같은 문서(job["sha256"])를 읽은 결과
       result_key(sha256, 엔진 버전)가 이미 있으면 처리기를 부르지 않고 그 결과 문자열을 쓴다. <- 멱등성
       없으면 processor.run(job)을 부르고, 결과를 json.dumps로 문자열로 만들어
       result_key(sha256, 엔진 버전)에 저장한다(r.set). 엔진이 바뀌면 옛 결과를 쓰지 않는다(D-036).
    4. 작업 해시에 status="succeeded", finished_at=clock(), result=<결과 JSON 문자열> 을 기록한다.
    5. PROCESSING_KEY에서 job_id를 지운다(r.lrem(PROCESSING_KEY, 1, job_id)).  <- 처리가 끝난 '뒤에' 지운다
    처리기가 예외를 던지면: handle_failure(r, job_id, str(예외), clock())를 부르고 job_id를 돌려준다.
    """
    job_id = claim_job(r, timeout_s)
    if job_id is None:
        return None

    r.hset(job_key(job_id), mapping={"status": "running", "started_at": clock()})
    job = get_job(r, job_id)
    if job is None:  # the id was queued without a record; nothing to process
        logger.error("job %s has no record; dropping it from processing", job_id)
        r.lrem(PROCESSING_KEY, 1, job_id)
        return job_id

    try:
        # The cache key includes the engine version, so a result from an older engine (or the
        # stub) is never reused after the engine changes (D-036).
        cache_key = result_key(job["sha256"], engine_tag(processor))
        result_json = r.get(cache_key)
        if result_json is None:  # first time this engine sees this document content
            result_json = json.dumps(processor.run(job), ensure_ascii=False)
            r.set(cache_key, result_json)
    except Exception as exc:  # noqa: BLE001 - every processing failure goes through retry/DLQ
        handle_failure(r, job_id, str(exc), clock())
        return job_id

    # Mark done, list the job under its customer, and leave "processing" in one transaction, only
    # after the work is finished. The customer list is scored by upload time (created_at), so the
    # extraction API shows the latest upload even if an older one finishes later (D-036).
    pipe = r.pipeline(transaction=True)
    pipe.hset(job_key(job_id), mapping={"status": "succeeded", "finished_at": clock(), "result": result_json})
    pipe.zadd(customer_documents_key(job["customer_id"]), {job_id: job["created_at"]})
    pipe.lrem(PROCESSING_KEY, 1, job_id)
    pipe.execute()
    return job_id


def handle_failure(r, job_id: str, error: str, now: int) -> str:
    """실패한 작업을 재시도로 예약하거나 실패 보관함으로 옮기고, 새 상태를 돌려준다.

    1. 시도 횟수를 1 늘린다: attempts = r.hincrby(job_key(job_id), "attempts", 1)
       last_error=error 도 기록한다.
    2. attempts < MAX_ATTEMPTS 이면 재시도:
       - 기다릴 시간(ms) = BACKOFF_BASE_MS * 2 ** (attempts - 1)   -> 1초, 2초, 4초 ... (지수 백오프)
       - DELAYED_KEY 정렬 집합에 {job_id: now + 기다릴 시간} 을 넣는다(r.zadd).
       - status="retry_scheduled", next_attempt_at=now + 기다릴 시간
       - "retry_scheduled"를 돌려준다.
    3. 아니면 포기:
       - DEAD_KEY 목록에 job_id를 넣는다(r.lpush).
       - status="failed", finished_at=now
       - "failed"를 돌려준다.
    4. 어느 경우든 PROCESSING_KEY에서 job_id를 지운다(r.lrem).
    """
    attempts = int(r.hincrby(job_key(job_id), "attempts", 1))
    pipe = r.pipeline(transaction=True)
    if attempts < MAX_ATTEMPTS:
        ready_at = now + BACKOFF_BASE_MS * 2 ** (attempts - 1)  # 1 s, 2 s, 4 s ...
        pipe.zadd(DELAYED_KEY, {job_id: ready_at})
        pipe.hset(
            job_key(job_id),
            mapping={"status": "retry_scheduled", "next_attempt_at": ready_at, "last_error": error},
        )
        status = "retry_scheduled"
    else:
        pipe.lpush(DEAD_KEY, job_id)
        pipe.hset(job_key(job_id), mapping={"status": "failed", "finished_at": now, "last_error": error})
        pipe.hdel(job_key(job_id), "next_attempt_at")
        status = "failed"
    pipe.lrem(PROCESSING_KEY, 1, job_id)
    pipe.execute()
    return status


def promote_due_retries(r, now: int) -> int:
    """다시 시도할 시각이 된(점수 <= now) 작업을 DELAYED_KEY에서 대기열로 되돌리고, 옮긴 개수를 돌려준다.

    찾기 → 재시도 목록에서 빼기 → status="queued" → 대기열에 넣기를 Lua 스크립트 하나로
    실행한다(PROMOTE_DUE_RETRIES_LUA). Redis는 스크립트를 중간에 끊지 않으므로, 도중에 worker가
    죽어도 작업이 사라지지 않고, worker가 여러 개여도 같은 작업을 두 번 넣지 않는다.
    """
    # One Lua script finds, removes, re-labels and re-queues the due jobs atomically, so a worker
    # crash cannot drop a job between ZREM and LPUSH and two workers cannot queue it twice (D-035).
    script = r.register_script(PROMOTE_DUE_RETRIES_LUA)
    return int(script(keys=[DELAYED_KEY, QUEUE_KEY], args=[now, JOB_KEY_PREFIX]))


def recover_orphans(r, now: int, visibility_timeout_ms: int = VISIBILITY_TIMEOUT_MS) -> int:
    """'처리 중'에 너무 오래 머문 작업을 꺼내고, 꺼낸 개수(되돌림 + 격리)를 돌려준다.

    worker가 처리 도중 죽으면 작업이 PROCESSING_KEY에 계속 남는다. started_at이
    now - visibility_timeout_ms 보다 오래된 작업은 죽은 worker의 것으로 보고 복구 횟수
    (recoveries)를 1 늘린다.
    - 복구 횟수가 MAX_RECOVERIES 미만이면 대기열로 되돌리고 status="queued"
    - MAX_RECOVERIES에 닿으면 worker를 계속 죽이는 '독이 든 작업'으로 보고 실패 보관함으로
      격리하고 status="failed"
    전부 Lua 스크립트 하나로 실행한다(RECOVER_ORPHANS_LUA).
    """
    # Atomic in one Lua script (D-035). A job claimed but not yet marked running has no started_at,
    # so created_at is used. Each recovery increments `recoveries`; at MAX_RECOVERIES the job is a
    # suspected poison message and goes to the dead letter queue instead of looping forever.
    # The timeout must exceed the longest real processing time, or live jobs are re-queued;
    # results are cached by document hash, so a duplicate run does no harm.
    script = r.register_script(RECOVER_ORPHANS_LUA)
    requeued, isolated = script(
        keys=[PROCESSING_KEY, QUEUE_KEY, DEAD_KEY],
        args=[now, visibility_timeout_ms, MAX_RECOVERIES, JOB_KEY_PREFIX],
    )
    if isolated:
        logger.error("isolated %d suspected poison job(s) in the dead letter queue", isolated)
    return int(requeued) + int(isolated)


# ----------------------------------------------------------------------------
# 아래는 Claude가 작성한 실행 루프. 위 함수들을 차례로 부르기만 한다.
# ----------------------------------------------------------------------------
def run_forever(
    r=None,
    processor: Processor | None = None,
    *,
    idle_timeout_s: float = 1.0,
    orphan_check_every_s: float = 10.0,
    stop: Callable[[], bool] | None = None,
) -> None:
    from redis.exceptions import RedisError

    r = r or get_redis()
    processor = processor or processor_from_env()
    logger.info("ocr worker started processor=%s", processor.name)
    orphan_supported = True
    last_orphan_check = 0.0
    while not (stop and stop()):
        try:
            promoted = promote_due_retries(r, now_ms())
            if promoted:
                logger.info("promoted %d retry job(s) to the queue", promoted)
            if orphan_supported and time.monotonic() - last_orphan_check >= orphan_check_every_s:
                last_orphan_check = time.monotonic()
                try:
                    handled = recover_orphans(r, now_ms())
                    if handled:
                        logger.warning("took %d orphaned job(s) out of processing (requeued or isolated)", handled)
                except NotImplementedError:
                    orphan_supported = False
                    logger.info("recover_orphans not implemented; running without orphan recovery")
            job_id = process_one(r, processor, timeout_s=idle_timeout_s)
            if job_id:
                job = get_job(r, job_id) or {}
                logger.info(
                    "job %s status=%s attempts=%s", job_id, job.get("status"), job.get("attempts")
                )
        except RedisError as exc:
            logger.error("redis unavailable: %s; retrying in 1s", exc)
            time.sleep(1)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    run_forever()


if __name__ == "__main__":
    main()
