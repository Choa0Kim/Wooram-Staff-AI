"""Tests for real inference with the legacy XGBoost model (D-032)."""
import hashlib
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import credit_model, prediction
from app.feature_catalog import CATALOG, SENSITIVE_SUFFIX, UNVERIFIED_SUFFIX, display_name
from app.main import app

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "ai" / "models"
META = json.loads((MODEL_DIR / "xgb-lc-grade-v1.meta.json").read_text(encoding="utf-8"))
REPO_CONTRACT = REPO_ROOT / "docs" / "prediction-contract.json"
WORKSPACE_CONTRACT = REPO_ROOT.parent / "_workspace" / "wooram-staff-ai" / "02_prediction-contract.json"
GRADE_ORDER = "ABCDEFG"  # best to worst


def badness(model: credit_model.CreditModel, features: dict) -> float:
    """Expected grade rank (A=0 ... G=6) under the model's class-to-grade mapping."""
    probabilities = model.predict(features).probabilities
    return float(sum(p * GRADE_ORDER.index(model.class_to_grade[i]) for i, p in enumerate(probabilities)))


class CreditModelArtifactTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = credit_model.get_credit_model()

    def test_model_file_hash_matches_metadata(self) -> None:
        digest = hashlib.sha256((MODEL_DIR / META["model_file"]).read_bytes()).hexdigest()
        self.assertEqual(digest, META["model_sha256"])

    def test_feature_order_matches_metadata(self) -> None:
        self.assertEqual(self.model.feature_names, [f["name"] for f in META["features"]])
        self.assertEqual(len(self.model.feature_names), 72)

    def test_catalog_covers_exactly_the_model_features(self) -> None:
        self.assertEqual(set(CATALOG), set(self.model.feature_names))

    def test_class_to_grade_is_the_reversed_mapping(self) -> None:
        self.assertEqual(META["class_to_grade"], {str(i): g for i, g in enumerate("GFEDCBA")})
        self.assertEqual(META["class_to_grade_status"], "inferred_from_model_behavior")

    def test_probabilities_sum_to_one_and_shap_adds_up(self) -> None:
        for customer_id, customer in prediction.load_synthetic_customers().items():
            with self.subTest(customer_id=customer_id):
                result = self.model.predict(customer["features"])
                self.assertAlmostEqual(float(result.probabilities.sum()), 1.0, places=5)
                margin = self.model.margin(customer["features"])[result.class_index]
                self.assertAlmostEqual(float(result.contributions.sum()) + result.bias, float(margin), places=4)


class SyntheticCustomerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = credit_model.get_credit_model()
        self.customers = prediction.load_synthetic_customers()

    def test_fixture_expected_outputs_still_hold(self) -> None:
        # expected values are a drift baseline recorded by the builder, not ground truth.
        for customer_id, customer in self.customers.items():
            with self.subTest(customer_id=customer_id):
                result = self.model.predict(customer["features"])
                grade = self.model.class_to_grade[result.class_index]
                self.assertEqual(grade, customer["expected"]["credit_grade"])
                for index, p in enumerate(result.probabilities):
                    expected = customer["expected"]["class_probabilities"][self.model.class_to_grade[index]]
                    self.assertAlmostEqual(float(p), expected, delta=1e-4)

    def test_risk_customer_is_graded_worse_than_prime(self) -> None:
        risk = self.customers["C002"]["expected"]["credit_grade"]
        prime = self.customers["C003"]["expected"]["credit_grade"]
        self.assertGreater(GRADE_ORDER.index(risk), GRADE_ORDER.index(prime))

    def test_riskier_lever_endpoints_do_not_improve_the_expected_grade(self) -> None:
        # Endpoint check from 02_grade-mapping-sweep.md on the normal customer. Some levers are
        # non-monotonic between the endpoints, and LC_mths_since_last_delinq moves the other way,
        # so it is deliberately not asserted here.
        meta = {f["name"]: f for f in META["features"]}
        base = self.customers["C001"]["features"]
        levers = {
            "LC_dti": (meta["LC_dti"]["split_min"], meta["LC_dti"]["split_max"]),
            "LC_bc_util": (meta["LC_bc_util"]["split_min"], meta["LC_bc_util"]["split_max"]),
            "LC_revol_util": (meta["LC_revol_util"]["split_min"], meta["LC_revol_util"]["split_max"]),
            "LC_revol_bal": (meta["LC_revol_bal"]["split_min"], meta["LC_revol_bal"]["split_max"]),
            "LC_annual_inc": (meta["LC_annual_inc"]["split_max"], meta["LC_annual_inc"]["split_min"]),
            "EMP_LENGTH_NUM": (10, 0),
            "LC_delinq_2yrs": (0, 3),
            "LC_inq_last_6mths": (0, 3),
            "학자금_연체횟수_분기": (0, 3),
        }
        for name, (safe, risky) in levers.items():
            with self.subTest(lever=name):
                self.assertGreater(
                    badness(self.model, {**base, name: risky}),
                    badness(self.model, {**base, name: safe}),
                )


class PredictionApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_prediction_matches_fixture_for_each_customer(self) -> None:
        for customer_id, customer in prediction.load_synthetic_customers().items():
            with self.subTest(customer_id=customer_id):
                response = self.client.get(f"/v1/customers/{customer_id}/prediction")
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("NaN", response.text)
                body = response.json()
                grade = customer["expected"]["credit_grade"]
                self.assertEqual(body["status"], "success")
                self.assertEqual(body["model_version"], META["model_version"])
                self.assertEqual(body["credit_grade"], grade)
                self.assertEqual(body["confidence"], body["class_probabilities"][grade])
                for factor in body["positive_factors"] + body["negative_factors"]:
                    self.assertEqual(factor["display_name"], display_name(factor["feature_name"]))
                    self.assertFalse(factor["actionable"])

    def test_unknown_customer_is_not_answered_with_another_customer(self) -> None:
        body = self.client.get("/v1/customers/C999/prediction").json()
        self.assertEqual(body["status"], "failed")
        self.assertEqual(body["error_code"], "CUSTOMER_NOT_FOUND")
        self.assertIsNone(body["credit_grade"])

    def test_empty_customer_id_is_invalid(self) -> None:
        result = prediction.build_prediction("  ")
        self.assertEqual((result.status, result.error_code), ("failed", "INVALID_CUSTOMER_ID"))

    def test_missing_model_returns_model_unavailable(self) -> None:
        credit_model.reset_credit_model()
        try:
            with patch.dict(os.environ, {"CREDIT_MODEL_PATH": str(MODEL_DIR / "does-not-exist.ubj")}):
                result = prediction.build_prediction("C001")
            self.assertEqual((result.status, result.error_code), ("failed", "MODEL_UNAVAILABLE"))
            self.assertIsNone(result.credit_grade)
        finally:
            credit_model.reset_credit_model()

    def test_non_numeric_feature_is_rejected_not_zero_filled(self) -> None:
        customers = prediction.load_synthetic_customers()
        broken = {**customers["C001"], "features": {**customers["C001"]["features"], "LC_dti": "high"}}
        with patch.object(prediction, "load_synthetic_customers", return_value={"C001": broken}):
            result = prediction.build_prediction("C001")
        self.assertEqual((result.status, result.error_code), ("failed", "INVALID_FEATURE_VALUE"))

    def test_missing_value_is_shown_as_text(self) -> None:
        self.assertEqual(prediction.factor_value(None), prediction.MISSING_DISPLAY)
        self.assertEqual(prediction.factor_value(3.0), 3.0)

    def test_sensitive_and_unverified_features_are_labelled(self) -> None:
        self.assertTrue(display_name("AGE_ORDINAL").endswith(SENSITIVE_SUFFIX))
        self.assertTrue(display_name("SEX_CD").endswith(SENSITIVE_SUFFIX))
        self.assertIn(UNVERIFIED_SUFFIX, display_name("MBR_RK"))
        self.assertNotIn(SENSITIVE_SUFFIX, display_name("LC_dti"))


class PredictionContractCopyTest(unittest.TestCase):
    SHARED_KEYS = ("current_implementation", "success_schema", "failure_schema", "error_codes", "safety_rules")

    def test_repo_contract_names_the_shipped_model(self) -> None:
        contract = json.loads(REPO_CONTRACT.read_text(encoding="utf-8"))
        self.assertEqual(contract["success_schema"]["model_version"], META["model_version"])
        self.assertEqual(contract["current_implementation"]["mode"], "legacy_model_inference")

    @unittest.skipUnless(WORKSPACE_CONTRACT.exists(), "workspace contract copy is outside this repository")
    def test_workspace_contract_copy_matches_repo_contract(self) -> None:
        repo = json.loads(REPO_CONTRACT.read_text(encoding="utf-8"))
        workspace = json.loads(WORKSPACE_CONTRACT.read_text(encoding="utf-8"))
        for key in self.SHARED_KEYS:
            with self.subTest(key=key):
                self.assertEqual(workspace.get(key), repo.get(key))


if __name__ == "__main__":
    unittest.main()
