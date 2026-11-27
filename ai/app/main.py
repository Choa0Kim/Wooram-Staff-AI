import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi import File
from fastapi import Query
from fastapi import Request
from fastapi import UploadFile
from fastapi.responses import JSONResponse

from .audit import build_demo_audit_trail
from .contracts import AuditTrailResponse
from .contracts import DocumentJobError
from .contracts import DocumentExtractionResult
from .contracts import HealthResponse
from .contracts import PredictionResult
from .contracts import RagTraceResponse
from .contracts import RagSearchRequest
from .contracts import RagSearchResponse
from .contracts import ReviewActionStateResponse
from .contracts import ReviewDraft
from .credit_model import CreditModelError
from .credit_model import get_credit_model
from .document_jobs import MAX_DOCUMENT_BYTES
from .document_jobs import ApiResult
from .document_jobs import accept_upload
from .document_jobs import job_status
from .document_jobs import queue_stats
from .documents import build_demo_document_extraction
from .prediction import build_prediction
from .rag import answer_rag_question
from .rag import load_rag_trace
from .review import build_demo_review_draft
from .review_actions import build_demo_review_action_state
from .review_actions import submit_review_action
# build_prediction: 기존 XGBoost 모델로 합성 고객의 신용등급과 SHAP 요인을 계산하는 함수


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # 서버가 켜질 때 모델을 한 번만 미리 불러온다. 실패해도 서버는 뜨고,
    # 예측 API가 MODEL_UNAVAILABLE 실패 응답을 돌려준다.
    try:
        get_credit_model()
    except CreditModelError:
        pass
    yield


app = FastAPI(
    title="WooRam Staff AI",
    version="0.1.0",
    description="Evidence-first APIs for an employee-reviewed credit workflow.",
    lifespan=lifespan,
)
#description=> 현재 이 API 서버기 무슨 용도로 만들어졌는지 텍스트로 설명
# 직원이 직접 검토하는 신용(대출/할부 등) 업무 프로세스를 지원하기 위한, 근거(데이터) 중심의 API



# 서버 상태 확인 API
@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse()

# /health 를 get 요청으로 보냄
# => 현재 서버가 정상적으로 켜져있는지 확인
# HealthResponse 형식의 데이터를 반환


# 고객 예측 데이터 조회 API
#{customer_id}: 동적으로 변하는 경로 매개변수
# => 특정 고객에 대한 신용 예측 결과를 조회.
@app.get(
    "/v1/customers/{customer_id}/prediction",
    response_model=PredictionResult,
    tags=["prediction"],
)
def get_prediction(customer_id: str) -> PredictionResult:
    return build_prediction(customer_id)
# url에서 전달받은 customer_id를 build_prediction 함수에 넘겨줌.
# 그리고 그 함수가 만들어낸 결과물을 PredictionResult 형식으로 클라이언트에게 반환


@app.get(
    "/v1/customers/{customer_id}/documents/latest/extraction",
    response_model=DocumentExtractionResult,
    tags=["documents"],
)
def get_latest_document_extraction(customer_id: str) -> DocumentExtractionResult:
    return build_demo_document_extraction(customer_id)


_UPLOAD_PATH = re.compile(r"^/v1/customers/[^/]+/documents$")
_MAX_UPLOAD_REQUEST_BYTES = MAX_DOCUMENT_BYTES + 64 * 1024  # file limit plus multipart overhead


# 입구에서 막기: 업로드 요청의 Content-Length가 한도를 넘으면 본문을 받기 전에 거절한다(D-035).
# 헤더가 없거나(분할 전송) 한도 안이면 업로드 처리 함수의 크기 확인으로 넘어간다.
@app.middleware("http")
async def reject_oversized_uploads(request: Request, call_next):
    if request.method == "POST" and _UPLOAD_PATH.match(request.url.path):
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > _MAX_UPLOAD_REQUEST_BYTES:
            error = DocumentJobError(
                error_code="DOCUMENT_TOO_LARGE",
                message=f"요청 크기가 한도({MAX_DOCUMENT_BYTES // (1024 * 1024)}MB)를 넘어 본문을 받기 전에 거절했습니다.",
            )
            return JSONResponse(status_code=413, content=error.model_dump(mode="json"))
    return await call_next(request)


def _respond(result: ApiResult) -> JSONResponse:
    return JSONResponse(
        status_code=result.status_code,
        content=result.body.model_dump(mode="json"),
        headers=result.headers,
    )


# 문서 업로드: 검사 → 케이스 전용 저장 → OCR 대기열 접수(202). 대기열이 가득 차면 429.
@app.post("/v1/customers/{customer_id}/documents", status_code=202, tags=["documents"])
def upload_document(customer_id: str, file: UploadFile = File(...)) -> JSONResponse:
    data = file.file.read(MAX_DOCUMENT_BYTES + 1)
    return _respond(accept_upload(customer_id, data))


@app.get("/v1/documents/jobs/{job_id}", tags=["documents"])
def get_document_job(job_id: str) -> JSONResponse:
    return _respond(job_status(job_id))


@app.get("/v1/documents/queue", tags=["documents"])
def get_document_queue() -> JSONResponse:
    return _respond(queue_stats())


@app.get(
    "/v1/rag/traces/{trace_id}",
    response_model=RagTraceResponse,
    tags=["rag"],
)
def get_rag_trace(trace_id: str) -> RagTraceResponse:
    return load_rag_trace(trace_id)


@app.post(
    "/v1/rag/search",
    response_model=RagSearchResponse,
    tags=["rag"],
)
def search_rag(request: RagSearchRequest) -> RagSearchResponse:
    return answer_rag_question(request)


@app.get(
    "/v1/rag/search",
    response_model=RagSearchResponse,
    tags=["rag"],
)
def search_rag_get(
    query: str = Query(min_length=2, max_length=300),
    customer_id: str | None = Query(default=None, max_length=32),
    method: str = Query(default="hybrid", pattern="^(hybrid|bm25)$"),
    top_k: int = Query(default=4, ge=1, le=8),
) -> RagSearchResponse:
    return answer_rag_question(
        RagSearchRequest(
            query=query,
            customer_id=customer_id,
            method=method,
            top_k=top_k,
        )
    )


@app.get(
    "/v1/customers/{customer_id}/review-draft",
    response_model=ReviewDraft,
    tags=["review"],
)
def get_review_draft(customer_id: str) -> ReviewDraft:
    return build_demo_review_draft(customer_id)


@app.get(
    "/v1/customers/{customer_id}/audit-events",
    response_model=AuditTrailResponse,
    tags=["audit"],
)
def get_audit_events(customer_id: str) -> AuditTrailResponse:
    return build_demo_audit_trail(customer_id)


@app.get(
    "/v1/customers/{customer_id}/review-actions",
    response_model=ReviewActionStateResponse,
    tags=["review"],
)
def get_review_actions(customer_id: str) -> ReviewActionStateResponse:
    return build_demo_review_action_state(customer_id)


@app.post(
    "/v1/customers/{customer_id}/review-actions/{action_id}",
    response_model=ReviewActionStateResponse,
    tags=["review"],
)
def post_review_action(customer_id: str, action_id: str) -> ReviewActionStateResponse:
    return submit_review_action(customer_id, action_id)
