from fastapi import FastAPI

from .contracts import HealthResponse
from .contracts import PredictionResult
from .prediction import build_demo_prediction

app = FastAPI(
    title="WooRam Staff AI",
    version="0.1.0",
    description="Evidence-first APIs for an employee-reviewed credit workflow.",
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse()


@app.get(
    "/v1/customers/{customer_id}/prediction",
    response_model=PredictionResult,
    tags=["prediction"],
)
def get_prediction(customer_id: str) -> PredictionResult:
    return build_demo_prediction(customer_id)
