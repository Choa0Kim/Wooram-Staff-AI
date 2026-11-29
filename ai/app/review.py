from .contracts import ReviewDraft
from .documents import latest_document_extraction
from .prediction import build_prediction
from .rag import load_rag_trace


DEMO_RAG_TRACE_ID = "rag-trace-supported-dsr-formula"


def build_demo_review_draft(customer_id: str) -> ReviewDraft:
    prediction = build_prediction(customer_id)
    document = latest_document_extraction(customer_id)
    rag_trace = load_rag_trace(DEMO_RAG_TRACE_ID)

    model_factors = [
        f"{factor.display_name}: {factor.feature_value}"
        for factor in prediction.negative_factors[:2]
    ]
    missing_items = [
        comparison.field_name
        for comparison in document.comparisons
        if comparison.status in {"missing", "low_confidence", "requires_review"}
    ]
    conflicts = [
        comparison.message
        for comparison in document.comparisons
        if comparison.status == "mismatch"
    ]
    # No readable application is itself a missing item (D-036), never an empty "all clear".
    if document.status != "success":
        missing_items.insert(0, "loan_application")
    if document.prompt_injection_risk:
        conflicts.append("문서에 심사 지시를 바꾸려는 문장이 있어 내용을 지시로 따르지 않고 직원 확인이 필요합니다.")
    policy_citations = [
        f"{citation.document_id} p.{citation.page_start}-{citation.page_end}: {citation.section}"
        for citation in rag_trace.answer.citations[:3]
    ]

    grade = prediction.credit_grade or "확인 필요"
    confidence = f"{prediction.confidence * 100:.1f}%" if prediction.confidence is not None else "확인 필요"
    summary = (
        f"{customer_id} 고객은 현재 {grade}등급으로 예측되며 신뢰도는 {confidence}입니다. "
        "문서 추출 결과와 정책 근거를 함께 확인한 뒤 직원이 최종 심사 의견을 확정해야 합니다."
    )

    return ReviewDraft(
        summary=summary,
        model_factors=model_factors,
        missing_items=missing_items,
        conflicts=conflicts,
        policy_citations=policy_citations,
        recommended_questions=[
            "누락된 연소득 증빙을 추가로 제출받았는가?",
            "희망 대출금 불일치가 입력 오류인지 고객 요청 변경인지 확인했는가?",
            "DSR 산출식과 적용 예외를 기준으로 상환능력 검토가 필요한가?",
        ],
    )
