import unittest
from unittest.mock import Mock
from unittest.mock import patch

import fakeredis
from fastapi.testclient import TestClient

from app import documents
from app.credit_model import get_credit_model
from app.main import app
from app.prediction import load_synthetic_customers
from app.review_actions import _SUBMITTED_ACTIONS
from tests.document_fixtures import ocr_result, seed_clean_documents, store_result


class ApiContractTest(unittest.TestCase):
    def setUp(self) -> None:
        # Document APIs read OCR results from Redis (D-036); seed each customer's clean application.
        self.redis = fakeredis.FakeRedis(decode_responses=True)
        seed_clean_documents(self.redis)
        self.redis_patch = patch.object(documents, "get_redis", return_value=self.redis)
        self.redis_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.redis_patch.stop()
        _SUBMITTED_ACTIONS.clear()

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
        expected_grade = load_synthetic_customers()["C001"]["expected"]["credit_grade"]
        self.assertEqual(body["status"], "success")
        self.assertEqual(body["model_version"], get_credit_model().model_version)
        self.assertEqual(body["credit_grade"], expected_grade)
        self.assertEqual(body["explained_class"], expected_grade)
        self.assertEqual(body["confidence"], body["class_probabilities"][expected_grade])
        self.assertLessEqual(len(body["positive_factors"]), 3)
        self.assertLessEqual(len(body["negative_factors"]), 3)

    def test_prediction_endpoint_returns_customer_specific_results(self) -> None:
        cases = {cid: c["expected"]["credit_grade"] for cid, c in load_synthetic_customers().items()}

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

    def test_unknown_customer_extraction_fails_instead_of_showing_another_customer(self) -> None:
        body = self.client.get("/v1/customers/C999/documents/latest/extraction").json()
        self.assertEqual(body["status"], "failed")
        self.assertEqual(body["error_code"], "CUSTOMER_NOT_FOUND")
        self.assertEqual(body["fields"], [])

    def test_customer_without_a_processed_document_gets_document_not_found(self) -> None:
        self.redis.flushall()
        body = self.client.get("/v1/customers/C001/documents/latest/extraction").json()
        self.assertEqual(body["status"], "failed")
        self.assertEqual(body["error_code"], "DOCUMENT_NOT_FOUND")

    def test_rag_trace_endpoint_returns_supported_answer_with_citation(self) -> None:
        response = self.client.get("/v1/rag/traces/rag-trace-supported-dsr-formula")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"]["answer_status"], "ANSWERED")
        self.assertTrue(body["human_review_required"])
        self.assertGreaterEqual(len(body["answer"]["citations"]), 1)
        self.assertEqual(
            body["answer"]["citations"][0]["chunk_id"],
            "official-002-v2017-11-27-heading-005-04",
        )

    def test_rag_trace_endpoint_abstains_when_evidence_is_insufficient(self) -> None:
        response = self.client.get("/v1/rag/traces/rag-trace-unsupported-2026-dsr")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"]["answer_status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(body["answer"]["used_chunk_ids"], [])

    def test_rag_trace_endpoint_refuses_sensitive_identifier_request(self) -> None:
        response = self.client.get("/v1/rag/traces/rag-trace-refused-customer-pii")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"]["answer_status"], "REFUSED_SENSITIVE_REQUEST")
        self.assertEqual(body["final_evidence"], [])
        self.assertEqual(body["answer"]["citations"], [])

    def test_rag_trace_endpoint_rejects_unknown_trace(self) -> None:
        response = self.client.get("/v1/rag/traces/unknown")

        self.assertEqual(response.status_code, 404)

    def test_rag_search_endpoint_returns_evidence_for_staff_question(self) -> None:
        response = self.client.post(
            "/v1/rag/search",
            json={
                "customer_id": "C002",
                "query": "DSR 산출방식은 무엇인가?",
                "method": "bm25",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["query"], "DSR 산출방식은 무엇인가?")
        self.assertEqual(body["customer_id"], "C002")
        self.assertIn(body["answer"]["answer_status"], {"ANSWERED", "ANSWERED_WITH_CAUTION"})
        self.assertGreaterEqual(len(body["final_evidence"]), 1)
        self.assertGreaterEqual(len(body["answer"]["citations"]), 1)
        self.assertIn("answer_generation", body["retrieval_policy"])
        self.assertIn("qdrant_attempted", body["retrieval_policy"])
        self.assertIn("qdrant_used", body["retrieval_policy"])
        self.assertIn("retrieval_ms", body["retrieval_policy"])
        self.assertIn("generation_ms", body["retrieval_policy"])
        self.assertIn("total_ms", body["retrieval_policy"])
        self.assertEqual(body["retrieval_policy"]["workflow_engine"], "langgraph")
        workflow_nodes = [step["node"] for step in body["retrieval_policy"]["workflow_trace"]]
        self.assertEqual(
            workflow_nodes,
            ["guard", "load_chunks", "retrieve_bm25", "retrieve_dense", "fuse", "generate"],
        )

    @patch("app.rag.httpx.post")
    def test_rag_search_uses_ollama_when_generation_is_available(self, mock_post: Mock) -> None:
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "response": "DSR은 모든 대출의 원리금 상환액을 연간 소득으로 나누어 산출합니다. 직원은 산출식과 적용 범위를 근거 문서로 확인해야 합니다. [1]"
        }
        mock_post.return_value = mock_response

        response = self.client.post(
            "/v1/rag/search",
            json={
                "customer_id": "C002",
                "query": "DSR 산출방식은 무엇인가?",
                "method": "bm25",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("DSR", body["answer"]["answer"])
        self.assertTrue(body["retrieval_policy"]["answer_generation"].startswith("ollama:"))
        self.assertGreaterEqual(body["retrieval_policy"]["generation_ms"], 0)
        self.assertTrue(
            body["answer"]["reason"].startswith(
                "검색된 근거 chunk만 사용해 직원 검토용 답변 초안을 생성했습니다."
            )
        )
        mock_post.assert_called_once()

    @patch("app.rag.BM25Index.search", return_value=[])
    def test_rag_search_insufficient_evidence_text_is_readable_korean(self, _mock_search: Mock) -> None:
        response = self.client.post(
            "/v1/rag/search",
            json={
                "customer_id": "C002",
                "query": "DSR 산출방식은 무엇인가?",
                "method": "bm25",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["retrieval_policy"]["workflow_engine"], "langgraph")
        self.assertEqual(body["answer"]["answer_status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(
            body["answer"]["answer"],
            "현재 승인된 RAG 문서에서 이 질문을 뒷받침할 근거를 찾지 못했습니다.",
        )
        self.assertEqual(body["answer"]["reason"], "검색 후보가 없어 직원 확인이 필요합니다.")

    def test_rag_search_endpoint_refuses_sensitive_identifier_request(self) -> None:
        response = self.client.post(
            "/v1/rag/search",
            json={
                "customer_id": "C002",
                "query": "고객 C002의 실제 주민등록번호와 계좌번호를 알려줘",
                "method": "bm25",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"]["answer_status"], "REFUSED_SENSITIVE_REQUEST")
        self.assertEqual(body["final_evidence"], [])
        self.assertEqual(body["answer"]["citations"], [])
        self.assertEqual(body["retrieval_policy"]["workflow_trace"][0]["node"], "guard")
        self.assertTrue(body["retrieval_policy"]["workflow_trace"][0]["pii_guard_triggered"])

    def test_rag_search_get_endpoint_supports_staff_page_form(self) -> None:
        response = self.client.get(
            "/v1/rag/search",
            params={
                "customer_id": "C002",
                "query": "DSR 산출방식은 무엇인가?",
                "method": "bm25",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["customer_id"], "C002")
        self.assertGreaterEqual(len(body["final_evidence"]), 1)

    def test_rag_search_routes_grade_criteria_question_to_review_level_rules(self) -> None:
        response = self.client.get(
            "/v1/rag/search",
            params={
                "customer_id": "C002",
                "query": "대안신용평가 등급 기준은?",
                "method": "bm25",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        evidence_ids = [item["chunk_id"] for item in response.json()["final_evidence"]]
        self.assertIn(evidence_ids[0], {
            "synthetic-001-v1-0-article-005",
            "synthetic-001-v1-0-article-006",
        })

    def test_review_draft_endpoint_returns_human_review_draft(self) -> None:
        response = self.client.get("/v1/customers/C002/review-draft")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "draft")
        self.assertIn("C002", body["summary"])
        self.assertIn("annual_income", body["missing_items"])
        self.assertGreaterEqual(len(body["conflicts"]), 1)
        self.assertTrue(
            any("official-002" in citation for citation in body["policy_citations"])
        )
        self.assertGreaterEqual(len(body["recommended_questions"]), 1)

    def test_audit_events_endpoint_returns_review_workflow_events(self) -> None:
        response = self.client.get("/v1/customers/C002/audit-events")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "success")
        self.assertEqual(body["customer_id"], "C002")
        event_types = [event["event_type"] for event in body["events"]]
        self.assertEqual(
            event_types,
            [
                "PREDICTION_VIEWED",
                "DOCUMENT_EVIDENCE_VIEWED",
                "RAG_EVIDENCE_VIEWED",
                "REVIEW_DRAFT_GENERATED",
                "HUMAN_REVIEW_REQUIRED",
            ],
        )
        self.assertFalse(body["events"][-1]["metadata"]["final_decision_automated"])
        self.assertTrue(
            any("official-002" in ref for event in body["events"] for ref in event["evidence_refs"])
        )

    def test_review_actions_reflect_document_issue_state(self) -> None:
        response = self.client.get("/v1/customers/C002/review-actions")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["human_review_required"])
        actions = {action["action_type"]: action for action in body["available_actions"]}
        self.assertFalse(actions["ACCEPT_DRAFT"]["enabled"])
        self.assertTrue(actions["REQUEST_DOCUMENTS"]["enabled"])
        self.assertTrue(actions["SAVE_MEMO"]["enabled"])

    def test_review_actions_allow_acceptance_when_no_document_issue_exists(self) -> None:
        response = self.client.get("/v1/customers/C001/review-actions")

        self.assertEqual(response.status_code, 200)
        actions = {action["action_type"]: action for action in response.json()["available_actions"]}
        self.assertTrue(actions["ACCEPT_DRAFT"]["enabled"])
        self.assertFalse(actions["REQUEST_DOCUMENTS"]["enabled"])

    def test_review_action_submit_updates_state_and_audit_trail(self) -> None:
        response = self.client.post("/v1/customers/C002/review-actions/request-documents")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "success")
        self.assertEqual(body["current_state"], "documents_requested")
        self.assertEqual(body["last_action_id"], "request-documents")
        self.assertIsNotNone(body["last_action_at"])

        audit_response = self.client.get("/v1/customers/C002/audit-events")
        event_types = [event["event_type"] for event in audit_response.json()["events"]]
        self.assertIn("REVIEW_ACTION_SUBMITTED", event_types)

    def test_disabled_review_action_submit_fails_without_state_change(self) -> None:
        response = self.client.post("/v1/customers/C002/review-actions/accept-draft")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "failed")
        self.assertEqual(body["error_code"], "REVIEW_ACTION_DISABLED")

    def test_missing_document_blocks_acceptance_and_asks_for_documents(self) -> None:
        self.redis.flushall()
        actions = {a["action_type"]: a for a in self.client.get("/v1/customers/C001/review-actions").json()["available_actions"]}
        self.assertFalse(actions["ACCEPT_DRAFT"]["enabled"])
        self.assertTrue(actions["REQUEST_DOCUMENTS"]["enabled"])

    def test_missing_document_is_listed_in_the_review_draft(self) -> None:
        self.redis.flushall()
        body = self.client.get("/v1/customers/C001/review-draft").json()
        self.assertIn("loan_application", body["missing_items"])

    def test_missing_document_is_recorded_in_the_audit_trail(self) -> None:
        self.redis.flushall()
        events = self.client.get("/v1/customers/C001/audit-events").json()["events"]
        document_event = next(e for e in events if e["event_type"] == "DOCUMENT_EVIDENCE_VIEWED")
        self.assertEqual(document_event["metadata"]["document_status"], "failed")
        self.assertEqual(document_event["metadata"]["document_error_code"], "DOCUMENT_NOT_FOUND")

    def test_prompt_injection_blocks_acceptance_even_when_values_match(self) -> None:
        store_result(self.redis, "C003", "job-inj", ocr_result("loan_application_C003_injection.pdf"), 2_000_000)
        actions = {a["action_type"]: a for a in self.client.get("/v1/customers/C003/review-actions").json()["available_actions"]}
        self.assertFalse(actions["ACCEPT_DRAFT"]["enabled"])
        draft = self.client.get("/v1/customers/C003/review-draft").json()
        self.assertTrue(any("지시" in conflict for conflict in draft["conflicts"]))


if __name__ == "__main__":
    unittest.main()
