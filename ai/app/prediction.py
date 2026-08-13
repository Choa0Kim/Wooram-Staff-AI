from .contracts import PredictionResult, ShapFactor


DEMO_PROBABILITIES = {
    "A": 0.02,
    "B": 0.15,
    "C": 0.68,
    "D": 0.10,
    "E": 0.03,
    "F": 0.01,
    "G": 0.01,
}


def build_demo_prediction(customer_id: str) -> PredictionResult:
    """Return a deterministic contract sample until the legacy model is wired."""
    if not customer_id.strip():
        return PredictionResult(
            status="failed",
            model_version="xgb-credit-v1",
            error_code="INVALID_CUSTOMER_ID",
        )

    return PredictionResult(
        status="success",
        model_version="xgb-credit-v1",
        credit_grade="C",
        class_probabilities=DEMO_PROBABILITIES,
        confidence=DEMO_PROBABILITIES["C"],
        explained_class="C",
        positive_factors=[
            ShapFactor(
                feature_name="telecom_payment_amount",
                display_name="통신비 납부 금액",
                feature_value=62_000,
                shap_value=0.24,
                direction="positive",
                actionable=False,
            ),
            ShapFactor(
                feature_name="subscription_count",
                display_name="정기구독 이용 수",
                feature_value=3,
                shap_value=0.11,
                direction="positive",
                actionable=False,
            ),
        ],
        negative_factors=[
            ShapFactor(
                feature_name="student_loan_overdue_count",
                display_name="학자금 연체 횟수",
                feature_value=1,
                shap_value=-0.18,
                direction="negative",
                actionable=False,
            )
        ],
    )
