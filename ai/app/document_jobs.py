"""Case-scoped document upload, OCR job status and queue statistics (stage 3-A, D-034).

Upload rules (final-project-plan 6.2, D-016): trust neither the file extension nor the
original filename; check the PDF magic bytes, size and page count; store the file under
a random name inside the customer's folder; record its sha256; never add it to the
global RAG corpus.

Backpressure: reject with 429 when the backlog (queued + processing + retry scheduled)
reaches the cap derived from the 60-second staff wait target:
    cap = TARGET_WAIT_MS / estimated job ms * worker count
OCR_QUEUE_MAX overrides the cap for experiments.

The cap is a soft limit: the check and the enqueue are separate steps, so simultaneous
uploads can pass the check together and exceed the cap by up to their number. This is
accepted on purpose (D-035): the cost is a few seconds of extra wait, no data is lost or
corrupted, and an atomic check would move the upload path into a Lua script that is hard
to verify under real concurrency.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from .contracts import DocumentJobError, DocumentJobStatus, DocumentQueueStats, DocumentUploadAccepted
from .ocr_queue import enqueue_job, get_job, get_redis, now_ms, queue_depth
from .prediction import load_synthetic_customers

PDF_MAGIC = b"%PDF-"
MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
MAX_DOCUMENT_PAGES = 3
TARGET_WAIT_MS = 60_000
UPLOAD_ERROR_CODES = (
    "CUSTOMER_NOT_FOUND",
    "DOCUMENT_TOO_LARGE",
    "UNSUPPORTED_DOCUMENT_TYPE",
    "UNREADABLE_PDF",
    "TOO_MANY_PAGES",
    "QUEUE_FULL",
    "QUEUE_UNAVAILABLE",
)
_JOB_ID = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class ApiResult:
    status_code: int
    body: BaseModel
    headers: dict[str, str] = field(default_factory=dict)


def estimated_job_ms() -> int:
    # 500 ms: measured Tesseract p95 (482 ms over 25 jobs) rounded up (D-036). It was 1000 ms,
    # the stub processor's fixed delay, until real OCR was measured.
    return max(1, int(os.getenv("OCR_ESTIMATED_JOB_MS", "500")))


def worker_count() -> int:
    return max(1, int(os.getenv("OCR_WORKER_COUNT", "1")))


def queue_max() -> int:
    configured = os.getenv("OCR_QUEUE_MAX")
    if configured:
        return max(1, int(configured))
    return max(1, TARGET_WAIT_MS // estimated_job_ms() * worker_count())


def estimated_wait_seconds(backlog: int) -> int:
    return math.ceil(backlog * estimated_job_ms() / worker_count() / 1000)


def storage_root() -> Path:
    return Path(os.getenv("CASE_DOCUMENT_DIR", "/data/case-documents"))


def _error(status_code: int, error_code: str, message: str, headers: dict[str, str] | None = None) -> ApiResult:
    return ApiResult(status_code, DocumentJobError(error_code=error_code, message=message), headers or {})


def _redis_errors() -> tuple[type[BaseException], ...]:
    from redis.exceptions import RedisError

    return (RedisError, OSError)


def accept_upload(customer_id: str, data: bytes) -> ApiResult:
    normalized = customer_id.strip().upper()
    if normalized not in load_synthetic_customers():
        return _error(404, "CUSTOMER_NOT_FOUND", "등록된 고객이 아닙니다.")
    if len(data) > MAX_DOCUMENT_BYTES:
        return _error(413, "DOCUMENT_TOO_LARGE", f"문서는 최대 {MAX_DOCUMENT_BYTES // (1024 * 1024)}MB까지 받습니다.")
    if not data.startswith(PDF_MAGIC):
        return _error(415, "UNSUPPORTED_DOCUMENT_TYPE", "PDF 문서만 받습니다(파일 내용 기준).")
    try:
        from pypdf import PdfReader

        pages = len(PdfReader(io.BytesIO(data)).pages)
    except Exception:  # noqa: BLE001 - any parse failure means we cannot process the file
        return _error(422, "UNREADABLE_PDF", "PDF를 읽을 수 없습니다.")
    if pages > MAX_DOCUMENT_PAGES:
        return _error(422, "TOO_MANY_PAGES", f"문서는 최대 {MAX_DOCUMENT_PAGES}쪽까지 받습니다.")

    try:
        r = get_redis()
        depth = queue_depth(r)
    except _redis_errors():
        return _error(503, "QUEUE_UNAVAILABLE", "문서 처리 대기열에 연결할 수 없습니다.")

    cap = queue_max()
    if depth["backlog"] >= cap:
        retry_after = max(1, estimated_wait_seconds(depth["backlog"]))
        return _error(
            429,
            "QUEUE_FULL",
            f"처리 대기 문서가 상한({cap}건)에 도달했습니다. 약 {retry_after}초 뒤 다시 시도하세요.",
            {"Retry-After": str(retry_after)},
        )

    job_id = uuid.uuid4().hex
    sha256 = hashlib.sha256(data).hexdigest()
    folder = storage_root() / normalized
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{job_id}.pdf"
    path.write_bytes(data)
    try:
        enqueue_job(r, job_id=job_id, customer_id=normalized, document_path=str(path), sha256=sha256, now=now_ms())
    except _redis_errors():
        path.unlink(missing_ok=True)
        return _error(503, "QUEUE_UNAVAILABLE", "문서 처리 대기열에 연결할 수 없습니다.")

    position = depth["backlog"] + 1
    return ApiResult(
        202,
        DocumentUploadAccepted(
            job_id=job_id,
            customer_id=normalized,
            status="queued",
            queue_position=position,
            estimated_wait_seconds=estimated_wait_seconds(position),
            document_sha256=sha256,
        ),
    )


def job_status(job_id: str) -> ApiResult:
    if not _JOB_ID.match(job_id):
        return _error(404, "JOB_NOT_FOUND", "작업을 찾을 수 없습니다.")
    try:
        job = get_job(get_redis(), job_id)
    except _redis_errors():
        return _error(503, "QUEUE_UNAVAILABLE", "문서 처리 대기열에 연결할 수 없습니다.")
    if job is None:
        return _error(404, "JOB_NOT_FOUND", "작업을 찾을 수 없습니다.")

    started, finished = job.get("started_at"), job.get("finished_at")
    return ApiResult(
        200,
        DocumentJobStatus(
            job_id=job["job_id"],
            customer_id=job["customer_id"],
            status=job["status"],
            attempts=job.get("attempts", 0),
            recoveries=job.get("recoveries", 0),
            created_at=job["created_at"],
            started_at=started,
            finished_at=finished,
            # wait: creation to the latest start (includes retry delays); processing: latest start to finish
            wait_ms=None if started is None else started - job["created_at"],
            processing_ms=None if (started is None or finished is None) else finished - started,
            next_attempt_at=job.get("next_attempt_at"),
            last_error=job.get("last_error") or None,
            result=job.get("result"),
        ),
    )


def queue_stats() -> ApiResult:
    try:
        depth = queue_depth(get_redis())
    except _redis_errors():
        return _error(503, "QUEUE_UNAVAILABLE", "문서 처리 대기열에 연결할 수 없습니다.")
    return ApiResult(
        200,
        DocumentQueueStats(
            **depth,
            queue_max=queue_max(),
            estimated_job_ms=estimated_job_ms(),
            worker_count=worker_count(),
        ),
    )
