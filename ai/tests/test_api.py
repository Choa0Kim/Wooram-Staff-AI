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


if __name__ == "__main__":
    unittest.main()
