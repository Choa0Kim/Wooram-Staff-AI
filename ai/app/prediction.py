from dataclasses import dataclass

from .contracts import PredictionResult, ShapFactor


@dataclass(frozen=True)
class DemoPrediction:
    credit_grade: str
    probabilities: dict[str, float]
    positive_factors: list[ShapFactor]
    negative_factors: list[ShapFactor]


DEMO_CASES = {
    "C001": DemoPrediction(
        credit_grade="C",
        probabilities={"A": 0.02, "B": 0.15, "C": 0.68, "D": 0.10, "E": 0.03, "F": 0.01, "G": 0.01},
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
    ),
    "C002": DemoPrediction(
        credit_grade="D",
        probabilities={"A": 0.01, "B": 0.06, "C": 0.19, "D": 0.57, "E": 0.11, "F": 0.04, "G": 0.02},
        positive_factors=[
            ShapFactor(
                feature_name="subscription_tenure_months",
                display_name="구독 유지 기간",
                feature_value=18,
                shap_value=0.09,
                direction="positive",
                actionable=False,
            )
        ],
        negative_factors=[
            ShapFactor(
                feature_name="recent_overdue_count",
                display_name="최근 연체 횟수",
                feature_value=3,
                shap_value=-0.31,
                direction="negative",
                actionable=True,
            ),
            ShapFactor(
                feature_name="telecom_late_payment_count",
                display_name="통신비 지연 납부 횟수",
                feature_value=2,
                shap_value=-0.19,
                direction="negative",
                actionable=True,
            ),
        ],
    ),
    "C003": DemoPrediction(
        credit_grade="B",
        probabilities={"A": 0.16, "B": 0.62, "C": 0.14, "D": 0.05, "E": 0.02, "F": 0.01, "G": 0.00},
        positive_factors=[
            ShapFactor(
                feature_name="utility_autopay_months",
                display_name="공과금 자동이체 유지 개월",
                feature_value=24,
                shap_value=0.28,
                direction="positive",
                actionable=False,
            ),
            ShapFactor(
                feature_name="telecom_payment_stability",
                display_name="통신비 납부 안정성",
                feature_value="high",
                shap_value=0.17,
                direction="positive",
                actionable=False,
            ),
        ],
        negative_factors=[
            ShapFactor(
                feature_name="thin_file_history_months",
                display_name="금융 이력 부족 기간",
                feature_value=7,
                shap_value=-0.08,
                direction="negative",
                actionable=False,
            )
        ],
    ),
}


DEFAULT_CUSTOMER_ID = "C001"


def build_demo_prediction(customer_id: str) -> PredictionResult:
    """Return deterministic customer-specific samples until the legacy model is wired."""
    normalized_customer_id = customer_id.strip().upper()
    if not normalized_customer_id:
        return PredictionResult(
            status="failed",
            model_version="xgb-credit-v1",
            error_code="INVALID_CUSTOMER_ID",
        )

    demo = DEMO_CASES.get(normalized_customer_id, DEMO_CASES[DEFAULT_CUSTOMER_ID])
    confidence = demo.probabilities[demo.credit_grade]

    return PredictionResult(
        status="success",
        model_version="xgb-credit-v1",
        credit_grade=demo.credit_grade,
        class_probabilities=demo.probabilities,
        confidence=confidence,
        explained_class=demo.credit_grade,
        positive_factors=demo.positive_factors,
        negative_factors=demo.negative_factors,
    )
