"""Document extraction for a customer: the latest real OCR result, compared with system values (D-036).

The OCR worker stores what the document says (fields, boxes, confidences, prompt-injection
signals), cached by document content hash. The comparison with this customer's system values is
made here, when the result is read, so the same PDF uploaded for another customer is compared
with that customer's values.

Failures are explicit and never filled with other data (fail closed):

- INVALID_CUSTOMER_ID         blank id
- CUSTOMER_NOT_FOUND          no system values for the id
- DOCUMENT_NOT_FOUND          no succeeded OCR job for the customer
- DOCUMENT_NOT_EXTRACTED      the latest job has no fields (e.g. the stub processor ran)
- DOCUMENT_STORE_UNAVAILABLE  Redis could not be read
"""
from __future__ import annotations

from pathlib import Path

from redis.exceptions import RedisError

from .contracts import DocumentComparison
from .contracts import DocumentExtractionResult
from .contracts import DocumentField
from .ocr_queue import customer_documents_key
from .ocr_queue import get_job
from .ocr_queue import get_redis

# System-of-record values for the synthetic customers. Must equal the expected_value column of
# _workspace/wooram-staff-ai/05_extraction-eval.tsv; tests/test_documents.py checks this against
# data/synthetic/loan-applications/ground_truth.json, which is generated from that table.
SYSTEM_VALUES = {
    "C001": {
        "customer_id": "C001",
        "annual_income": 42000000,
        "requested_amount": 18000000,
        "loan_purpose": "생활 안정 자금",
    },
    "C002": {
        "customer_id": "C002",
        "annual_income": 36000000,
        "requested_amount": 50000000,
        "loan_purpose": "사업 운영 자금",
    },
    "C003": {
        "customer_id": "C003",
        "annual_income": 51000000,
        "requested_amount": 12000000,
        "loan_purpose": "의료비",
    },
}

NO_EXTRACTION_VERSION = "none"
FIELD_KEYS = ("name", "display_name", "value", "confidence", "page", "evidence_text", "bbox")
# Restated in _workspace/wooram-staff-ai/04_document-schema.json "extraction_source";
# tests/test_documents.py fails if the two diverge.
EXTRACTION_ERROR_CODES = (
    "INVALID_CUSTOMER_ID",
    "CUSTOMER_NOT_FOUND",
    "DOCUMENT_NOT_FOUND",
    "DOCUMENT_NOT_EXTRACTED",
    "DOCUMENT_STORE_UNAVAILABLE",
)
LOW_CONFIDENCE_THRESHOLD = 0.6


def _failed(error_code: str, version: str = NO_EXTRACTION_VERSION) -> DocumentExtractionResult:
    return DocumentExtractionResult(status="failed", extraction_model_version=version, error_code=error_code)


def latest_document_extraction(customer_id: str, r=None) -> DocumentExtractionResult:
    normalized_customer_id = customer_id.strip().upper()
    if not normalized_customer_id:
        return _failed("INVALID_CUSTOMER_ID")
    system_values = SYSTEM_VALUES.get(normalized_customer_id)
    if system_values is None:
        return _failed("CUSTOMER_NOT_FOUND")

    try:
        r = r or get_redis()
        latest = r.zrevrange(customer_documents_key(normalized_customer_id), 0, 0)
        job = get_job(r, latest[0]) if latest else None
    except RedisError:
        return _failed("DOCUMENT_STORE_UNAVAILABLE")
    if job is None:
        return _failed("DOCUMENT_NOT_FOUND")

    result = job.get("result") or {}
    version = str(result.get("extraction_model_version") or result.get("engine") or NO_EXTRACTION_VERSION)
    if not result.get("fields"):
        return _failed("DOCUMENT_NOT_EXTRACTED", version)

    fields = [DocumentField(**{key: field.get(key) for key in FIELD_KEYS}) for field in result["fields"]]
    injection = bool(result.get("prompt_injection_risk"))
    security_flags = ["case_scoped_processing", "not_indexed_for_rag", f"ocr_engine:{result.get('engine', 'unknown')}"]
    if injection:
        security_flags.append("prompt_injection_detected")

    return DocumentExtractionResult(
        status="success",
        document_id=f"DOC-{normalized_customer_id}-{job['job_id'][:8]}",
        document_type="synthetic_loan_application",
        document_name=Path(job.get("document_path") or f"{job['job_id']}.pdf").name,
        customer_id=normalized_customer_id,
        extraction_model_version=version,
        source_scope="case_scoped_customer_document",
        storage_policy="not_added_to_global_rag_corpus",
        prompt_injection_risk=injection,
        fields=fields,
        comparisons=[_compare(field, system_values[field.name]) for field in fields],
        security_flags=security_flags,
    )


def _compare(field: DocumentField, system_value: str | int | float | None) -> DocumentComparison:
    if field.value is None:
        return DocumentComparison(
            field_name=field.name,
            document_value=field.value,
            system_value=system_value,
            status="missing",
            message=f"{field.display_name} 값이 문서에서 추출되지 않았습니다.",
        )
    if field.confidence < LOW_CONFIDENCE_THRESHOLD:
        return DocumentComparison(
            field_name=field.name,
            document_value=field.value,
            system_value=system_value,
            status="low_confidence",
            message=f"{field.display_name} 추출 신뢰도가 낮습니다.",
        )
    if field.value != system_value:
        return DocumentComparison(
            field_name=field.name,
            document_value=field.value,
            system_value=system_value,
            status="mismatch",
            message=f"{field.display_name} 문서 값과 시스템 값이 다릅니다.",
        )
    if field.requires_review:
        return DocumentComparison(
            field_name=field.name,
            document_value=field.value,
            system_value=system_value,
            status="requires_review",
            message=f"{field.display_name} 근거 위치 확인이 필요합니다.",
        )
    return DocumentComparison(
        field_name=field.name,
        document_value=field.value,
        system_value=system_value,
        status="matched",
        message=f"{field.display_name} 값이 일치합니다.",
    )
