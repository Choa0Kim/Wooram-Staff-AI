import unittest

import fakeredis
from pydantic import ValidationError

from app.contracts import DocumentExtractionResult, DocumentField, PredictionResult, ReviewDraft, ShapFactor
from app.documents import latest_document_extraction
from app.prediction import build_prediction, load_synthetic_customers
from tests.document_fixtures import seed_clean_documents


PROBABILITIES = {
    "A": 0.02,
    "B": 0.15,
    "C": 0.68,
    "D": 0.10,
    "E": 0.03,
    "F": 0.01,
    "G": 0.01,
}


class PredictionContractTest(unittest.TestCase):
    def test_success_explains_predicted_class(self) -> None:
        result = PredictionResult(
            status="success",
            model_version="xgb-credit-v1",
            credit_grade="C",
            class_probabilities=PROBABILITIES,
            confidence=0.68,
            explained_class="C",
            positive_factors=[
                ShapFactor(
                    feature_name="income",
                    display_name="연소득",
                    feature_value=42_000_000,
                    shap_value=0.31,
                    direction="positive",
                    actionable=False,
                )
            ],
        )
        self.assertEqual(result.explained_class, result.credit_grade)

    def test_failure_cannot_be_disguised_as_f_grade(self) -> None:
        with self.assertRaises(ValidationError):
            PredictionResult(
                status="failed",
                model_version="xgb-credit-v1",
                credit_grade="F",
                error_code="MODEL_UNAVAILABLE",
            )

    def test_failure_requires_error_code(self) -> None:
        with self.assertRaises(ValidationError):
            PredictionResult(status="failed", model_version="xgb-credit-v1")

    def test_probabilities_must_sum_to_one(self) -> None:
        with self.assertRaises(ValidationError):
            PredictionResult(
                status="success",
                model_version="xgb-credit-v1",
                credit_grade="C",
                class_probabilities={**PROBABILITIES, "C": 0.5},
                confidence=0.5,
                explained_class="C",
            )


class DocumentContractTest(unittest.TestCase):
    def test_valid_normalized_bbox(self) -> None:
        field = DocumentField(
            name="annual_income",
            display_name="연소득",
            value=42_000_000,
            confidence=0.93,
            page=1,
            evidence_text="연소득 42,000,000원",
            bbox=(110, 220, 430, 260),
        )
        self.assertFalse(field.requires_review)

    def test_missing_bbox_requires_review(self) -> None:
        field = DocumentField(
            name="loan_purpose",
            display_name="대출 목적",
            value="운영 자금",
            confidence=0.55,
            page=1,
            evidence_text="대출 목적: 운영 자금",
        )
        self.assertTrue(field.requires_review)

    def test_invalid_bbox_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            DocumentField(
                name="customer_id",
                display_name="고객번호",
                value="C001",
                confidence=0.8,
                page=1,
                evidence_text="고객번호 C001",
                bbox=(800, 100, 1100, 150),
            )

    def test_successful_document_extraction_requires_four_fields(self) -> None:
        redis = fakeredis.FakeRedis(decode_responses=True)
        seed_clean_documents(redis)
        result = latest_document_extraction("C002", r=redis)
        self.assertEqual(result.status, "success")
        self.assertEqual(len(result.fields), 4)
        self.assertEqual(len(result.comparisons), 4)
        self.assertIn("not_indexed_for_rag", result.security_flags)

    def test_document_contract_rejects_incomplete_success(self) -> None:
        with self.assertRaises(ValidationError):
            DocumentExtractionResult(
                status="success",
                extraction_model_version="doc-extract-demo-v1",
                document_id="DOC-C001-001",
            )


class ReviewDraftContractTest(unittest.TestCase):
    def test_status_cannot_be_approved(self) -> None:
        with self.assertRaises(ValidationError):
            ReviewDraft(summary="test", status="approved")


class ModelPredictionContractTest(unittest.TestCase):
    def test_model_prediction_matches_contract(self) -> None:
        result = build_prediction("C001")
        self.assertEqual(result.status, "success")
        self.assertEqual(result.confidence, result.class_probabilities[result.credit_grade])
        self.assertEqual(result.explained_class, result.credit_grade)
        self.assertLessEqual(len(result.positive_factors), 3)
        self.assertLessEqual(len(result.negative_factors), 3)

    def test_model_prediction_varies_by_customer_id(self) -> None:
        expected = {cid: c["expected"]["credit_grade"] for cid, c in load_synthetic_customers().items()}
        self.assertEqual(len(set(expected.values())), 3)
        for customer_id, grade in expected.items():
            with self.subTest(customer_id=customer_id):
                self.assertEqual(build_prediction(customer_id).credit_grade, grade)

    def test_empty_customer_id_returns_failed_contract(self) -> None:
        result = build_prediction(" ")
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_code, "INVALID_CUSTOMER_ID")


if __name__ == "__main__":
    unittest.main()
