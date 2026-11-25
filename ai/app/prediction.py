"""Credit prediction from the legacy XGBoost model for the synthetic demo customers.

Customers C001-C003 are fictitious; their 72 feature values come from
ai/app/fixtures/synthetic_credit_features.json (scripts/build_synthetic_credit_features.py).
Failures are returned as failed results with an error code, never as a grade.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .contracts import PredictionResult, ShapFactor
from .credit_model import CreditModelError, get_credit_model, loaded_model_version
from .feature_catalog import display_name

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "synthetic_credit_features.json"
MISSING_DISPLAY = "값 없음(결측)"
MAX_FACTORS = 3


@lru_cache(maxsize=1)
def load_synthetic_customers() -> dict[str, dict]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["customers"]


def factor_value(value: float | None) -> str | float:
    """JSON has no NaN; a missing input is shown as text."""
    return MISSING_DISPLAY if value is None else value


def _failed(model_version: str, error_code: str) -> PredictionResult:
    return PredictionResult(status="failed", model_version=model_version, error_code=error_code)


def _valid_number(value) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value))


def build_prediction(customer_id: str) -> PredictionResult:
    normalized_customer_id = customer_id.strip().upper()
    if not normalized_customer_id:
        return _failed(loaded_model_version(), "INVALID_CUSTOMER_ID")

    try:
        customers = load_synthetic_customers()
    except (OSError, ValueError, KeyError):
        return _failed(loaded_model_version(), "CUSTOMER_DATA_UNAVAILABLE")
    customer = customers.get(normalized_customer_id)
    if customer is None:
        return _failed(loaded_model_version(), "CUSTOMER_NOT_FOUND")

    try:
        model = get_credit_model()
    except CreditModelError:
        return _failed("unavailable", "MODEL_UNAVAILABLE")

    features = customer["features"]
    if set(features) != set(model.feature_names) or not all(_valid_number(v) for v in features.values()):
        return _failed(model.model_version, "INVALID_FEATURE_VALUE")

    try:
        result = model.predict(features)
    except Exception:  # noqa: BLE001 - surfaced as a failed result, never as a grade
        return _failed(model.model_version, "PREDICTION_FAILED")

    grades = model.class_to_grade
    probabilities = {grades[index]: float(p) for index, p in enumerate(result.probabilities)}
    credit_grade = grades[result.class_index]

    contributions = result.contributions
    order = np.argsort(contributions)
    positive = [int(i) for i in order[::-1] if contributions[i] > 0][:MAX_FACTORS]
    negative = [int(i) for i in order if contributions[i] < 0][:MAX_FACTORS]

    def factor(index: int, direction: str) -> ShapFactor:
        name = model.feature_names[index]
        return ShapFactor(
            feature_name=name,
            display_name=display_name(name),
            feature_value=factor_value(features[name]),
            shap_value=float(contributions[index]),
            direction=direction,
            actionable=False,
        )

    return PredictionResult(
        status="success",
        model_version=model.model_version,
        credit_grade=credit_grade,
        class_probabilities=probabilities,
        confidence=probabilities[credit_grade],
        explained_class=credit_grade,
        positive_factors=[factor(i, "positive") for i in positive],
        negative_factors=[factor(i, "negative") for i in negative],
    )
