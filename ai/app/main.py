from fastapi import FastAPI

from .contracts import HealthResponse

app = FastAPI(
    title="WooRam Staff AI",
    version="0.1.0",
    description="Evidence-first APIs for an employee-reviewed credit workflow.",
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse()
