from .contracts import AuditEvent, AuditTrailResponse
from .documents import latest_document_extraction
from .prediction import build_prediction
from .rag import load_rag_trace
from .review_actions import review_action_audit_events


DEMO_RAG_TRACE_ID = "rag-trace-supported-dsr-formula"


def build_demo_audit_trail(customer_id: str) -> AuditTrailResponse:
    prediction = build_prediction(customer_id)
    document = latest_document_extraction(customer_id)
    rag_trace = load_rag_trace(DEMO_RAG_TRACE_ID)

    grade = prediction.credit_grade or "unknown"
    conflict_count = sum(1 for item in document.comparisons if item.status == "mismatch")
    missing_count = sum(1 for item in document.comparisons if item.status == "missing")
    first_citation = rag_trace.answer.citations[0].chunk_id if rag_trace.answer.citations else "none"

    events = [
        AuditEvent(
            event_id=f"audit-{customer_id}-001",
            event_type="PREDICTION_VIEWED",
            customer_id=customer_id,
            actor="staff-demo-user",
            occurred_at="2026-08-20T09:00:00Z",
            summary=f"직원이 {customer_id} 고객의 예측 등급 {grade}와 SHAP 근거를 조회했다.",
            evidence_refs=[f"prediction:{customer_id}"],
            metadata={"credit_grade": grade, "model_version": prediction.model_version},
        ),
        AuditEvent(
            event_id=f"audit-{customer_id}-002",
            event_type="DOCUMENT_EVIDENCE_VIEWED",
            customer_id=customer_id,
            actor="staff-demo-user",
            occurred_at="2026-08-20T09:01:00Z",
            summary="직원이 케이스 범위 고객문서의 추출값, bbox, 문서-시스템 비교 결과를 조회했다.",
            evidence_refs=[document.document_id or f"document:{customer_id}"],
            metadata={
                "missing_count": missing_count,
                "conflict_count": conflict_count,
                "document_status": document.status,
                "document_error_code": document.error_code or "",
                "prompt_injection_risk": bool(document.prompt_injection_risk),
            },
        ),
        AuditEvent(
            event_id=f"audit-{customer_id}-003",
            event_type="RAG_EVIDENCE_VIEWED",
            customer_id=customer_id,
            actor="staff-demo-user",
            occurred_at="2026-08-20T09:02:00Z",
            summary="직원이 승인된 공식문서 기반 Evidence RAG citation을 조회했다.",
            evidence_refs=[first_citation],
            metadata={"trace_id": rag_trace.trace_id, "answer_status": rag_trace.answer.answer_status},
        ),
        AuditEvent(
            event_id=f"audit-{customer_id}-004",
            event_type="REVIEW_DRAFT_GENERATED",
            customer_id=customer_id,
            actor="system",
            occurred_at="2026-08-20T09:03:00Z",
            summary="시스템이 예측, 문서 비교, 정책 근거를 묶어 직원 검토 초안을 생성했다.",
            evidence_refs=[f"review-draft:{customer_id}", first_citation],
            metadata={"status": "draft"},
        ),
        AuditEvent(
            event_id=f"audit-{customer_id}-005",
            event_type="HUMAN_REVIEW_REQUIRED",
            customer_id=customer_id,
            actor="system",
            occurred_at="2026-08-20T09:04:00Z",
            summary="최종 심사 판단은 자동화하지 않고 직원 검토가 필요하도록 표시했다.",
            evidence_refs=[f"review-draft:{customer_id}"],
            metadata={"final_decision_automated": False},
        ),
    ]
    events.extend(review_action_audit_events(customer_id))
    return AuditTrailResponse(customer_id=customer_id, status="success", events=events)
