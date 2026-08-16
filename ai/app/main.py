from fastapi import FastAPI

from .contracts import DocumentExtractionResult
from .contracts import HealthResponse
from .contracts import PredictionResult
from .documents import build_demo_document_extraction
from .prediction import build_demo_prediction
# build_demo_prediction: 예측 데이터를 만들어내는 함수

app = FastAPI(
    title="WooRam Staff AI",
    version="0.1.0",
    description="Evidence-first APIs for an employee-reviewed credit workflow.",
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
    return build_demo_prediction(customer_id)
# url에서 전달받은 customer_id를 build_demo_prediction 함수에 넘겨줌.
# 그리고 그 함수가 만들어낸 결과물을 PredictionResult 형식으로 클라이언트에게 반환


@app.get(
    "/v1/customers/{customer_id}/documents/latest/extraction",
    response_model=DocumentExtractionResult,
    tags=["documents"],
)
def get_latest_document_extraction(customer_id: str) -> DocumentExtractionResult:
    return build_demo_document_extraction(customer_id)
