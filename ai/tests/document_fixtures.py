"""Store OCR results built from the synthetic ground truth, as the OCR worker would (D-036).

Values and boxes come from data/synthetic/loan-applications/ground_truth.json (which
scripts/build_synthetic_loan_applications.py --check ties to 05_extraction-eval.tsv).
Confidences are not part of the ground truth; a fixed 0.9 is used for read values and 0.0 for
blanks, so the comparison statuses equal the table's expected statuses.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.ocr_queue import customer_documents_key, job_key

GROUND_TRUTH_PATH = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "loan-applications" / "ground_truth.json"
FIXTURE_CONFIDENCE = 0.9


def ground_truth() -> dict:
    return json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))


def truth_document(file_name: str) -> dict:
    return next(doc for doc in ground_truth()["documents"] if doc["file"] == file_name)


def ocr_result(file_name: str, prompt_injection: bool | None = None) -> dict:
    """The processor-shaped result for one synthetic document."""
    doc = truth_document(file_name)
    displays = {"customer_id": "고객번호", "annual_income": "연소득",
                "requested_amount": "희망 대출금", "loan_purpose": "대출 목적"}
    fields = []
    for name, info in doc["fields"].items():
        blank = info["value"] is None
        fields.append({
            "name": name, "display_name": displays[name], "value": info["value"],
            "confidence": 0.0 if blank else FIXTURE_CONFIDENCE, "page": 1,
            "evidence_text": f"{displays[name]} 항목이 비어 있습니다." if blank else info["printed_text"],
            "bbox": info["line_bbox"],
        })
    risk = doc["prompt_injection_expected"] if prompt_injection is None else prompt_injection
    return {"engine": "fixture", "extraction_model_version": "fixture-from-ground-truth", "fields": fields,
            "prompt_injection_risk": risk, "prompt_injection_matches": ["skip_review_and_approve"] if risk else []}


def store_result(r, customer_id: str, job_id: str, result: dict, created_at: int) -> None:
    """Write a succeeded job and list it under the customer, the way ocr_worker.process_one does."""
    r.hset(job_key(job_id), mapping={
        "job_id": job_id, "customer_id": customer_id, "document_path": f"/data/case-documents/{customer_id}/{job_id}.pdf",
        "sha256": "f" * 64, "status": "succeeded", "attempts": 0, "created_at": created_at,
        "started_at": created_at, "finished_at": created_at, "result": json.dumps(result, ensure_ascii=False),
    })
    r.zadd(customer_documents_key(customer_id), {job_id: created_at})


def seed_clean_documents(r) -> None:
    """C001, C002 and C003 each with their own clean application."""
    for i, customer_id in enumerate(("C001", "C002", "C003")):
        store_result(r, customer_id, f"job-{customer_id.lower()}", ocr_result(f"loan_application_{customer_id}.pdf"),
                     created_at=1_000_000 + i)
