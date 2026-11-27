"""Tests for document upload, OCR job status and queue statistics (stage 3-A, D-034)."""
import hashlib
import io
import json
import os
import tempfile
import typing
import unittest
from pathlib import Path
from unittest.mock import patch

import fakeredis
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app import document_jobs
from app.contracts import DocumentJobState
from app.main import app
from app.ocr_queue import JOB_STATUSES, QUEUE_KEY, job_key

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCUMENT_SCHEMA = REPO_ROOT.parent / "_workspace" / "wooram-staff-ai" / "04_document-schema.json"


def make_pdf(pages: int = 1) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=595, height=842)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class DocumentUploadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.redis = fakeredis.FakeRedis(decode_responses=True)
        self.storage = tempfile.TemporaryDirectory()
        self.env = patch.dict(
            os.environ,
            {"CASE_DOCUMENT_DIR": self.storage.name, "OCR_ESTIMATED_JOB_MS": "1000", "OCR_WORKER_COUNT": "1"},
        )
        self.env.start()
        os.environ.pop("OCR_QUEUE_MAX", None)
        self.redis_patch = patch.object(document_jobs, "get_redis", return_value=self.redis)
        self.redis_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.redis_patch.stop()
        self.env.stop()
        self.storage.cleanup()

    def upload(self, data: bytes, customer_id: str = "C001", filename: str = "../../신청서 원본.pdf"):
        return self.client.post(
            f"/v1/customers/{customer_id}/documents", files={"file": (filename, data, "application/pdf")}
        )

    def stored_files(self) -> list[Path]:
        return [p for p in Path(self.storage.name).rglob("*") if p.is_file()]

    def test_valid_pdf_is_stored_case_scoped_and_queued(self) -> None:
        pdf = make_pdf()
        response = self.upload(pdf)
        self.assertEqual(response.status_code, 202)
        body = response.json()
        self.assertEqual(body["status"], "queued")
        self.assertEqual(body["queue_position"], 1)
        self.assertEqual(body["document_sha256"], hashlib.sha256(pdf).hexdigest())
        self.assertEqual(body["storage_policy"], "not_added_to_global_rag_corpus")
        stored = self.stored_files()
        self.assertEqual(stored, [Path(self.storage.name) / "C001" / f"{body['job_id']}.pdf"])
        self.assertNotIn("신청서", stored[0].name)  # the original filename is never used
        self.assertEqual(stored[0].read_bytes(), pdf)
        self.assertEqual(self.redis.lrange(QUEUE_KEY, 0, -1), [body["job_id"]])
        self.assertEqual(self.redis.hget(job_key(body["job_id"]), "customer_id"), "C001")

    def test_lowercase_customer_id_is_normalized(self) -> None:
        response = self.upload(make_pdf(), customer_id="c002")
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["customer_id"], "C002")

    def test_unknown_customer_is_rejected_and_nothing_is_stored(self) -> None:
        response = self.upload(make_pdf(), customer_id="C999")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error_code"], "CUSTOMER_NOT_FOUND")
        self.assertEqual(self.stored_files(), [])
        self.assertEqual(self.redis.llen(QUEUE_KEY), 0)

    def test_type_is_checked_by_content_not_by_extension(self) -> None:
        response = self.upload(b"PK\x03\x04 this is a zip file", filename="loan.pdf")
        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.json()["error_code"], "UNSUPPORTED_DOCUMENT_TYPE")

    def test_oversized_document_is_rejected(self) -> None:
        response = self.upload(b"%PDF-" + b"0" * document_jobs.MAX_DOCUMENT_BYTES)
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error_code"], "DOCUMENT_TOO_LARGE")

    def test_an_oversized_request_is_rejected_from_its_header_before_the_body_is_read(self) -> None:
        response = self.upload(b"%PDF-" + b"0" * (document_jobs.MAX_DOCUMENT_BYTES + 200_000))
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error_code"], "DOCUMENT_TOO_LARGE")
        self.assertIn("본문을 받기 전에", response.json()["message"])  # rejected by the middleware
        self.assertEqual(self.stored_files(), [])

    def test_unreadable_pdf_is_rejected(self) -> None:
        response = self.upload(b"%PDF-1.7 not really a pdf")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error_code"], "UNREADABLE_PDF")

    def test_too_many_pages_is_rejected(self) -> None:
        response = self.upload(make_pdf(pages=document_jobs.MAX_DOCUMENT_PAGES + 1))
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error_code"], "TOO_MANY_PAGES")

    def test_backpressure_rejects_with_retry_after_when_the_backlog_hits_the_cap(self) -> None:
        os.environ["OCR_QUEUE_MAX"] = "2"
        self.assertEqual(self.upload(make_pdf()).status_code, 202)
        self.assertEqual(self.upload(make_pdf()).status_code, 202)
        response = self.upload(make_pdf())
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["error_code"], "QUEUE_FULL")
        self.assertEqual(response.headers["Retry-After"], "2")  # 2 waiting jobs x 1000 ms / 1 worker
        self.assertEqual(self.redis.llen(QUEUE_KEY), 2)
        self.assertEqual(len(self.stored_files()), 2)

    def test_default_cap_comes_from_the_60_second_wait_target(self) -> None:
        self.assertEqual(document_jobs.queue_max(), 60)  # 60 000 ms / 1000 ms x 1 worker
        with patch.dict(os.environ, {"OCR_WORKER_COUNT": "2"}):
            self.assertEqual(document_jobs.queue_max(), 120)

    def test_queue_unavailable_returns_503(self) -> None:
        server = fakeredis.FakeServer()
        server.connected = False
        with patch.object(document_jobs, "get_redis", return_value=fakeredis.FakeRedis(server=server)):
            response = self.upload(make_pdf())
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error_code"], "QUEUE_UNAVAILABLE")
        self.assertEqual(self.stored_files(), [])

    def test_job_status_reports_a_queued_job(self) -> None:
        job_id = self.upload(make_pdf()).json()["job_id"]
        body = self.client.get(f"/v1/documents/jobs/{job_id}").json()
        self.assertEqual(body["status"], "queued")
        self.assertEqual(body["attempts"], 0)
        self.assertIsNone(body["wait_ms"])

    def test_job_status_computes_wait_and_processing_times(self) -> None:
        job_id = self.upload(make_pdf()).json()["job_id"]
        created = int(self.redis.hget(job_key(job_id), "created_at"))
        self.redis.hset(
            job_key(job_id),
            mapping={"status": "succeeded", "started_at": created + 300, "finished_at": created + 1300,
                     "result": json.dumps({"engine": "stub"})},
        )
        body = self.client.get(f"/v1/documents/jobs/{job_id}").json()
        self.assertEqual((body["wait_ms"], body["processing_ms"]), (300, 1000))
        self.assertEqual(body["result"], {"engine": "stub"})

    def test_unknown_job_is_404(self) -> None:
        self.assertEqual(self.client.get("/v1/documents/jobs/" + "0" * 32).status_code, 404)
        self.assertEqual(self.client.get("/v1/documents/jobs/not-a-job-id").status_code, 404)

    def test_queue_stats_report_counts_and_cap(self) -> None:
        self.upload(make_pdf())
        body = self.client.get("/v1/documents/queue").json()
        self.assertEqual(body["queued"], 1)
        self.assertEqual(body["backlog"], 1)
        self.assertEqual(body["queue_max"], 60)


class DocumentQueueContractTest(unittest.TestCase):
    def test_job_states_match_between_queue_and_api_contract(self) -> None:
        self.assertEqual(tuple(typing.get_args(DocumentJobState)), JOB_STATUSES)

    @unittest.skipUnless(DOCUMENT_SCHEMA.exists(), "workspace document schema is outside this repository")
    def test_workspace_schema_matches_the_code(self) -> None:
        schema = json.loads(DOCUMENT_SCHEMA.read_text(encoding="utf-8"))
        queue = schema.get("upload_and_queue", {})
        self.assertEqual(tuple(queue.get("job_statuses", [])), JOB_STATUSES)
        self.assertEqual(tuple(queue.get("upload_error_codes", [])), document_jobs.UPLOAD_ERROR_CODES)
        self.assertEqual(queue.get("max_document_bytes"), document_jobs.MAX_DOCUMENT_BYTES)
        self.assertEqual(queue.get("max_document_pages"), document_jobs.MAX_DOCUMENT_PAGES)
        self.assertEqual(queue.get("target_wait_ms"), document_jobs.TARGET_WAIT_MS)


if __name__ == "__main__":
    unittest.main()
