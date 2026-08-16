from .contracts import DocumentComparison
from .contracts import DocumentExtractionResult
from .contracts import DocumentField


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


def build_demo_document_extraction(customer_id: str) -> DocumentExtractionResult:
    normalized_customer_id = customer_id.strip().upper()
    if not normalized_customer_id:
        return DocumentExtractionResult(
            status="failed",
            extraction_model_version="doc-extract-demo-v1",
            error_code="INVALID_CUSTOMER_ID",
        )

    fields_by_customer = {
        "C001": [
            _field("customer_id", "고객번호", "C001", 0.98, "고객번호: C001", (92, 132, 232, 164)),
            _field("annual_income", "연소득", 42000000, 0.93, "연소득: 42,000,000원", (92, 246, 380, 282)),
            _field("requested_amount", "희망 대출금", 18000000, 0.91, "희망 대출금: 18,000,000원", (92, 314, 448, 350)),
            _field("loan_purpose", "대출 목적", "생활 안정 자금", 0.88, "대출 목적: 생활 안정 자금", (92, 386, 430, 422)),
        ],
        "C002": [
            _field("customer_id", "고객번호", "C002", 0.97, "고객번호: C002", (92, 132, 232, 164)),
            _field("annual_income", "연소득", None, 0.31, "연소득 항목이 비어 있음", None),
            _field("requested_amount", "희망 대출금", 30000000, 0.89, "희망 대출금: 30,000,000원", (92, 314, 448, 350)),
            _field("loan_purpose", "대출 목적", "사업 운영 자금", 0.86, "대출 목적: 사업 운영 자금", (92, 386, 430, 422)),
        ],
        "C003": [
            _field("customer_id", "고객번호", "C003", 0.98, "고객번호: C003", (92, 132, 232, 164)),
            _field("annual_income", "연소득", 51000000, 0.94, "연소득: 51,000,000원", (92, 246, 380, 282)),
            _field("requested_amount", "희망 대출금", 12000000, 0.92, "희망 대출금: 12,000,000원", (92, 314, 448, 350)),
            _field("loan_purpose", "대출 목적", "의료비", 0.84, "대출 목적: 의료비", (92, 386, 308, 422)),
        ],
    }

    fields = fields_by_customer.get(normalized_customer_id, fields_by_customer["C001"])
    system_values = SYSTEM_VALUES.get(normalized_customer_id, SYSTEM_VALUES["C001"])

    return DocumentExtractionResult(
        status="success",
        document_id=f"DOC-{normalized_customer_id}-001",
        document_type="synthetic_loan_application",
        document_name=f"loan_application_{normalized_customer_id}.pdf",
        customer_id=normalized_customer_id,
        extraction_model_version="doc-extract-demo-v1",
        source_scope="case_scoped_customer_document",
        storage_policy="not_added_to_global_rag_corpus",
        prompt_injection_risk=False,
        fields=fields,
        comparisons=[_compare(field, system_values[field.name]) for field in fields],
        security_flags=[
            "synthetic_document_only",
            "case_scoped_processing",
            "not_indexed_for_rag",
        ],
    )


def _field(
    name: str,
    display_name: str,
    value: str | int | None,
    confidence: float,
    evidence_text: str,
    bbox: tuple[int, int, int, int] | None,
) -> DocumentField:
    return DocumentField(
        name=name,
        display_name=display_name,
        value=value,
        confidence=confidence,
        page=1,
        evidence_text=evidence_text,
        bbox=bbox,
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
    if field.confidence < 0.6:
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
