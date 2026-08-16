import unittest

from fastapi.testclient import TestClient

from app.main import app


class ApiContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "service": "wooram-staff-ai",
            },
        )

    def test_prediction_endpoint_returns_success_contract(self) -> None:
        response = self.client.get("/v1/customers/C001/prediction")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "success")
        self.assertEqual(body["model_version"], "xgb-credit-v1")
        self.assertEqual(body["credit_grade"], "C")
        self.assertEqual(body["explained_class"], "C")
        self.assertEqual(body["confidence"], body["class_probabilities"]["C"])
        self.assertLessEqual(len(body["positive_factors"]), 3)
        self.assertLessEqual(len(body["negative_factors"]), 3)

    def test_prediction_endpoint_returns_customer_specific_results(self) -> None:
        cases = {
            "C001": "C",
            "C002": "D",
            "C003": "B",
        }

        for customer_id, expected_grade in cases.items():
            with self.subTest(customer_id=customer_id):
                response = self.client.get(f"/v1/customers/{customer_id}/prediction")

                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["credit_grade"], expected_grade)
                self.assertEqual(body["confidence"], body["class_probabilities"][expected_grade])

    def test_latest_document_extraction_returns_case_scoped_contract(self) -> None:
        response = self.client.get("/v1/customers/C002/documents/latest/extraction")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "success")
        self.assertEqual(body["customer_id"], "C002")
        self.assertEqual(body["source_scope"], "case_scoped_customer_document")
        self.assertEqual(body["storage_policy"], "not_added_to_global_rag_corpus")
        self.assertFalse(body["prompt_injection_risk"])
        self.assertEqual(len(body["fields"]), 4)
        self.assertEqual(len(body["comparisons"]), 4)
        statuses = {comparison["field_name"]: comparison["status"] for comparison in body["comparisons"]}
        self.assertEqual(statuses["annual_income"], "missing")
        self.assertEqual(statuses["requested_amount"], "mismatch")


if __name__ == "__main__":
    unittest.main()
