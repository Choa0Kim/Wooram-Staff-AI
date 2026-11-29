"""Tests for the extraction API reading real OCR results (stage 3-B, D-036)."""
import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fakeredis
from redis.exceptions import ConnectionError as RedisConnectionError

from app import document_jobs
from app.documents import EXTRACTION_ERROR_CODES, LOW_CONFIDENCE_THRESHOLD, SYSTEM_VALUES, latest_document_extraction
from tests.document_fixtures import ground_truth, ocr_result, store_result

DOCUMENT_SCHEMA = Path(__file__).resolve().parents[2].parent / "_workspace" / "wooram-staff-ai" / "04_document-schema.json"


def statuses(result) -> dict[str, str]:
    return {comparison.field_name: comparison.status for comparison in result.comparisons}


class LatestDocumentExtractionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.redis = fakeredis.FakeRedis(decode_responses=True)

    def test_unknown_customer_gets_a_failure_not_another_customers_data(self) -> None:
        store_result(self.redis, "C001", "job-c001", ocr_result("loan_application_C001.pdf"), 1)
        result = latest_document_extraction("C999", r=self.redis)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_code, "CUSTOMER_NOT_FOUND")
        self.assertEqual(result.fields, [])

    def test_blank_customer_id_is_invalid(self) -> None:
        self.assertEqual(latest_document_extraction("  ", r=self.redis).error_code, "INVALID_CUSTOMER_ID")

    def test_no_processed_document_is_reported_as_not_found(self) -> None:
        result = latest_document_extraction("C001", r=self.redis)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_code, "DOCUMENT_NOT_FOUND")
        self.assertEqual(result.comparisons, [])

    def test_stored_ocr_result_is_compared_with_the_system_values(self) -> None:
        store_result(self.redis, "C002", "job-c002", ocr_result("loan_application_C002.pdf"), 1)
        result = latest_document_extraction("c002", r=self.redis)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.customer_id, "C002")
        self.assertEqual(result.extraction_model_version, "fixture-from-ground-truth")
        self.assertEqual(statuses(result), {"customer_id": "matched", "annual_income": "missing",
                                            "requested_amount": "mismatch", "loan_purpose": "matched"})
        self.assertEqual(result.fields[0].bbox, (91, 135, 274, 153))  # the printed box, not a demo constant

    def test_the_same_document_for_another_customer_is_compared_with_that_customers_values(self) -> None:
        store_result(self.redis, "C002", "job-x", ocr_result("loan_application_C003.pdf"), 1)
        result = latest_document_extraction("C002", r=self.redis)
        self.assertEqual(statuses(result), {"customer_id": "mismatch", "annual_income": "mismatch",
                                            "requested_amount": "mismatch", "loan_purpose": "mismatch"})

    def test_the_most_recently_uploaded_success_is_used(self) -> None:
        store_result(self.redis, "C002", "job-new", ocr_result("loan_application_C002.pdf"), 200)
        store_result(self.redis, "C002", "job-old", ocr_result("loan_application_C003.pdf"), 100)
        result = latest_document_extraction("C002", r=self.redis)
        self.assertIn("job-new"[:8], result.document_id)
        self.assertEqual(statuses(result)["annual_income"], "missing")

    def test_a_result_without_fields_is_not_shown_as_an_extraction(self) -> None:
        store_result(self.redis, "C001", "job-stub", {"engine": "stub", "delay_ms": 1000}, 1)
        result = latest_document_extraction("C001", r=self.redis)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_code, "DOCUMENT_NOT_EXTRACTED")

    def test_unreachable_store_fails_closed(self) -> None:
        broken = Mock()
        broken.zrevrange.side_effect = RedisConnectionError("redis is down")
        result = latest_document_extraction("C001", r=broken)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_code, "DOCUMENT_STORE_UNAVAILABLE")

    def test_prompt_injection_is_flagged_on_the_result(self) -> None:
        store_result(self.redis, "C003", "job-inj", ocr_result("loan_application_C003_injection.pdf"), 1)
        result = latest_document_extraction("C003", r=self.redis)
        self.assertTrue(result.prompt_injection_risk)
        self.assertIn("prompt_injection_detected", result.security_flags)
        self.assertIn("not_indexed_for_rag", result.security_flags)


class SystemValuesAgreementTest(unittest.TestCase):
    def test_system_values_equal_the_synthetic_ground_truth(self) -> None:
        expected = {doc["customer_id"]: doc["system_values"] for doc in ground_truth()["documents"]}
        for customer_id, values in expected.items():
            with self.subTest(customer_id=customer_id):
                self.assertEqual(SYSTEM_VALUES[customer_id], values)


class WorkspaceSchemaTest(unittest.TestCase):
    @unittest.skipUnless(DOCUMENT_SCHEMA.exists(), "workspace document schema is outside this repository")
    def test_extraction_section_matches_the_code(self) -> None:
        section = json.loads(DOCUMENT_SCHEMA.read_text(encoding="utf-8")).get("extraction_source", {})
        self.assertEqual(tuple(section.get("error_codes", [])), EXTRACTION_ERROR_CODES)
        self.assertEqual(section.get("low_confidence_threshold"), LOW_CONFIDENCE_THRESHOLD)
        with patch.dict(os.environ, {}):
            os.environ.pop("OCR_ESTIMATED_JOB_MS", None)
            self.assertEqual(section.get("estimated_job_ms_default"), document_jobs.estimated_job_ms())


if __name__ == "__main__":
    unittest.main()
