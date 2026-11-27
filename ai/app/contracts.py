from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: Literal["wooram-staff-ai"] = "wooram-staff-ai"


CreditGrade = Literal["A", "B", "C", "D", "E", "F", "G"]


class ShapFactor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_name: str
    display_name: str
    feature_value: str | int | float
    shap_value: float
    direction: Literal["positive", "negative"]
    actionable: bool

    @model_validator(mode="after")
    def validate_direction(self) -> "ShapFactor":
        if self.direction == "positive" and self.shap_value <= 0:
            raise ValueError("a positive factor must have a positive SHAP value")
        if self.direction == "negative" and self.shap_value >= 0:
            raise ValueError("a negative factor must have a negative SHAP value")
        return self


class PredictionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "failed"]
    model_version: str
    credit_grade: CreditGrade | None = None
    class_probabilities: dict[CreditGrade, float] | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    explained_class: CreditGrade | None = None
    positive_factors: list[ShapFactor] = Field(default_factory=list, max_length=3)
    negative_factors: list[ShapFactor] = Field(default_factory=list, max_length=3)
    error_code: str | None = None

    @model_validator(mode="after")
    def validate_result_state(self) -> "PredictionResult":
        result_fields = (
            self.credit_grade,
            self.class_probabilities,
            self.confidence,
            self.explained_class,
        )
        if self.status == "failed":
            if any(value is not None for value in result_fields):
                raise ValueError("failed prediction must not synthesize model results")
            if not self.error_code:
                raise ValueError("failed prediction requires error_code")
            return self

        if any(value is None for value in result_fields):
            raise ValueError("successful prediction requires grade, probabilities and explanation")
        assert self.class_probabilities is not None
        assert self.credit_grade is not None
        assert self.confidence is not None
        if set(self.class_probabilities) != set("ABCDEFG"):
            raise ValueError("probabilities must contain exactly grades A through G")
        if any(not 0 <= value <= 1 for value in self.class_probabilities.values()):
            raise ValueError("each class probability must be in the 0..1 range")
        if abs(sum(self.class_probabilities.values()) - 1.0) > 1e-6:
            raise ValueError("class probabilities must sum to 1")
        if abs(self.confidence - self.class_probabilities[self.credit_grade]) > 1e-6:
            raise ValueError("confidence must equal the predicted grade probability")
        if self.explained_class != self.credit_grade:
            raise ValueError("SHAP must explain the predicted class")
        return self


class DocumentField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["customer_id", "annual_income", "requested_amount", "loan_purpose"]
    display_name: str
    value: str | int | float | None
    confidence: float = Field(ge=0, le=1)
    page: int = Field(ge=1)
    evidence_text: str
    bbox: tuple[int, int, int, int] | None = None
    bbox_format: Literal["xyxy_normalized_1000"] = "xyxy_normalized_1000"
    requires_review: bool = False

    @model_validator(mode="after")
    def validate_bbox(self) -> "DocumentField":
        if self.bbox is None:
            self.requires_review = True
            return self
        x1, y1, x2, y2 = self.bbox
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            raise ValueError("bbox must be ordered xyxy coordinates in the 0..1000 range")
        return self


class DocumentComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_name: Literal["customer_id", "annual_income", "requested_amount", "loan_purpose"]
    document_value: str | int | float | None
    system_value: str | int | float | None
    status: Literal["matched", "mismatch", "missing", "low_confidence", "requires_review"]
    message: str


class DocumentExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "failed"]
    document_id: str | None = None
    document_type: Literal["synthetic_loan_application"] | None = None
    document_name: str | None = None
    customer_id: str | None = None
    extraction_model_version: str
    source_scope: Literal["case_scoped_customer_document"] | None = None
    storage_policy: Literal["not_added_to_global_rag_corpus"] | None = None
    prompt_injection_risk: bool | None = None
    fields: list[DocumentField] = Field(default_factory=list)
    comparisons: list[DocumentComparison] = Field(default_factory=list)
    security_flags: list[str] = Field(default_factory=list)
    error_code: str | None = None

    @model_validator(mode="after")
    def validate_result_state(self) -> "DocumentExtractionResult":
        if self.status == "failed":
            if self.fields or self.comparisons:
                raise ValueError("failed extraction must not synthesize document results")
            if not self.error_code:
                raise ValueError("failed extraction requires error_code")
            return self

        required = (
            self.document_id,
            self.document_type,
            self.document_name,
            self.customer_id,
            self.source_scope,
            self.storage_policy,
            self.prompt_injection_risk,
        )
        if any(value is None for value in required):
            raise ValueError("successful extraction requires document metadata")
        if len(self.fields) != 4:
            raise ValueError("successful extraction requires exactly four MVP fields")
        field_names = {"customer_id", "annual_income", "requested_amount", "loan_purpose"}
        if {field.name for field in self.fields} != field_names:
            raise ValueError("document fields must match the four MVP fields")
        if {comparison.field_name for comparison in self.comparisons} != field_names:
            raise ValueError("comparisons must cover the four MVP fields")
        return self


DocumentJobState = Literal["queued", "running", "succeeded", "retry_scheduled", "failed"]


class DocumentUploadAccepted(BaseModel):
    """202 response: the document is stored case-scoped and queued for OCR."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    customer_id: str
    status: Literal["queued"]
    queue_position: int = Field(ge=1)
    estimated_wait_seconds: int = Field(ge=0)
    document_sha256: str
    storage_policy: Literal["not_added_to_global_rag_corpus"] = "not_added_to_global_rag_corpus"


class DocumentJobStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    customer_id: str
    status: DocumentJobState
    attempts: int = Field(ge=0)
    recoveries: int = Field(default=0, ge=0)  # times recovered after a worker died while processing it
    created_at: int
    started_at: int | None = None
    finished_at: int | None = None
    wait_ms: int | None = None
    processing_ms: int | None = None
    next_attempt_at: int | None = None
    last_error: str | None = None
    result: dict[str, Any] | None = None


class DocumentQueueStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queued: int
    processing: int
    retry_scheduled: int
    dead: int
    backlog: int
    queue_max: int
    estimated_job_ms: int
    worker_count: int


class DocumentJobError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["failed"] = "failed"
    error_code: str
    message: str


class ReviewDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    model_factors: list[str] = Field(default_factory=list)
    missing_items: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    policy_citations: list[str] = Field(default_factory=list)
    recommended_questions: list[str] = Field(default_factory=list)
    status: Literal["draft"] = "draft"


class RagCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str | None = None
    document_title: str | None = None
    source_type: Literal["OFFICIAL_PUBLIC", "SYNTHETIC_INTERNAL"] | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    score: float
    text_preview: str


class RagAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_status: Literal[
        "ANSWERED",
        "ANSWERED_WITH_CAUTION",
        "INSUFFICIENT_EVIDENCE",
        "REFUSED_SENSITIVE_REQUEST",
    ]
    answer: str
    reason: str
    matched_terms: list[str] = Field(default_factory=list)
    used_chunk_ids: list[str] = Field(default_factory=list)
    citations: list[RagCitation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_sensitive_boundary(self) -> "RagAnswer":
        if self.answer_status == "REFUSED_SENSITIVE_REQUEST":
            if self.used_chunk_ids or self.citations:
                raise ValueError("sensitive request refusal must not cite retrieved chunks")
        if self.answer_status == "ANSWERED" and not self.citations:
            raise ValueError("answered RAG response requires at least one citation")
        return self


class RagTraceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    created_at: str
    query: str
    category: Literal["supported", "ambiguous", "unsupported", "sensitive"]
    expected_status: str
    retrieval_policy: dict[str, Any]
    hybrid_candidates: list[RagCitation] = Field(default_factory=list)
    final_evidence: list[RagCitation] = Field(default_factory=list)
    answer: RagAnswer
    human_review_required: bool


class RagSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=300)
    customer_id: str | None = Field(default=None, max_length=32)
    method: Literal["hybrid", "bm25"] = "hybrid"
    top_k: int = Field(default=4, ge=1, le=8)


class RagSearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    customer_id: str | None = None
    retrieval_mode: Literal["hybrid", "bm25_fallback", "failed"]
    answer: RagAnswer
    final_evidence: list[RagCitation] = Field(default_factory=list)
    retrieval_policy: dict[str, Any] = Field(default_factory=dict)
    human_review_required: bool
    error_code: str | None = None

    @model_validator(mode="after")
    def validate_result_state(self) -> "RagSearchResponse":
        if self.retrieval_mode == "failed" and not self.error_code:
            raise ValueError("failed RAG search requires error_code")
        if self.answer.answer_status == "ANSWERED" and not self.final_evidence:
            raise ValueError("answered RAG search requires final evidence")
        return self


class AuditEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    event_type: Literal[
        "PREDICTION_VIEWED",
        "DOCUMENT_EVIDENCE_VIEWED",
        "RAG_EVIDENCE_VIEWED",
        "REVIEW_DRAFT_GENERATED",
        "HUMAN_REVIEW_REQUIRED",
        "REVIEW_ACTION_SUBMITTED",
    ]
    customer_id: str
    actor: str
    occurred_at: str
    summary: str
    evidence_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class AuditTrailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str
    status: Literal["success", "failed"]
    events: list[AuditEvent] = Field(default_factory=list)
    error_code: str | None = None

    @model_validator(mode="after")
    def validate_result_state(self) -> "AuditTrailResponse":
        if self.status == "failed" and not self.error_code:
            raise ValueError("failed audit trail requires error_code")
        if self.status == "success" and self.error_code is not None:
            raise ValueError("successful audit trail must not include error_code")
        return self


class ReviewActionOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: str
    action_type: Literal["ACCEPT_DRAFT", "REQUEST_DOCUMENTS", "SAVE_MEMO"]
    label: str
    status_after_action: Literal["draft_accepted", "documents_requested", "memo_saved"]
    enabled: bool
    requires_human_confirmation: bool = True
    reason: str


class ReviewActionStateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str
    status: Literal["success", "failed"]
    current_state: Literal["draft_ready", "draft_accepted", "documents_requested", "memo_saved", "failed"]
    human_review_required: bool
    available_actions: list[ReviewActionOption] = Field(default_factory=list)
    last_action_id: str | None = None
    last_action_label: str | None = None
    last_action_at: str | None = None
    error_code: str | None = None

    @model_validator(mode="after")
    def validate_result_state(self) -> "ReviewActionStateResponse":
        if self.status == "failed" and not self.error_code:
            raise ValueError("failed review action state requires error_code")
        if self.status == "success" and not self.available_actions:
            raise ValueError("successful review action state requires actions")
        return self
