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


if __name__ == "__main__":
    unittest.main()
