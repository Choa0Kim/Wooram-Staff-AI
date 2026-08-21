package kr.co.wooram.staff.home;

import java.util.List;
import java.util.Map;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;

@Component
public class AiClient {
    private final RestClient restClient;

    public AiClient(@Value("${wooram.ai-base-url}") String aiBaseUrl) {
        this.restClient = RestClient.builder()
                .baseUrl(aiBaseUrl)
                .build();
    }

    public PredictionResult getPrediction(String customerId) {
        try {
            PredictionResult result = restClient.get()
                    .uri("/v1/customers/{customerId}/prediction", customerId)
                    .retrieve()
                    .body(PredictionResult.class);
            return result != null ? result : unavailable();
        } catch (RestClientException ex) {
            return unavailable();
        }
    }

    public DocumentExtractionResult getLatestDocumentExtraction(String customerId) {
        try {
            DocumentExtractionResult result = restClient.get()
                    .uri("/v1/customers/{customerId}/documents/latest/extraction", customerId)
                    .retrieve()
                    .body(DocumentExtractionResult.class);
            return result != null ? result : documentUnavailable();
        } catch (RestClientException ex) {
            return documentUnavailable();
        }
    }

    public RagTraceResponse getRagTrace(String traceId) {
        try {
            RagTraceResponse result = restClient.get()
                    .uri("/v1/rag/traces/{traceId}", traceId)
                    .retrieve()
                    .body(RagTraceResponse.class);
            return result != null ? result : ragUnavailable(traceId);
        } catch (RestClientException ex) {
            return ragUnavailable(traceId);
        }
    }

    public RagSearchResponse searchRag(String customerId, String query) {
        try {
            RagSearchResponse result = restClient.get()
                    .uri(uriBuilder -> uriBuilder
                            .path("/v1/rag/search")
                            .queryParam("customer_id", customerId)
                            .queryParam("query", query)
                            .queryParam("method", "hybrid")
                            .queryParam("top_k", 4)
                            .build())
                    .retrieve()
                    .body(RagSearchResponse.class);
            return result != null ? result : ragSearchUnavailable(customerId, query);
        } catch (RestClientException ex) {
            return ragSearchUnavailable(customerId, query);
        }
    }

    public ReviewDraftResult getReviewDraft(String customerId) {
        try {
            ReviewDraftResult result = restClient.get()
                    .uri("/v1/customers/{customerId}/review-draft", customerId)
                    .retrieve()
                    .body(ReviewDraftResult.class);
            return result != null ? result : reviewDraftUnavailable();
        } catch (RestClientException ex) {
            return reviewDraftUnavailable();
        }
    }

    public AuditTrailResult getAuditTrail(String customerId) {
        try {
            AuditTrailResult result = restClient.get()
                    .uri("/v1/customers/{customerId}/audit-events", customerId)
                    .retrieve()
                    .body(AuditTrailResult.class);
            return result != null ? result : auditUnavailable(customerId);
        } catch (RestClientException ex) {
            return auditUnavailable(customerId);
        }
    }

    public ReviewActionStateResult getReviewActions(String customerId) {
        try {
            ReviewActionStateResult result = restClient.get()
                    .uri("/v1/customers/{customerId}/review-actions", customerId)
                    .retrieve()
                    .body(ReviewActionStateResult.class);
            return result != null ? result : reviewActionsUnavailable(customerId);
        } catch (RestClientException ex) {
            return reviewActionsUnavailable(customerId);
        }
    }

    public ReviewActionStateResult submitReviewAction(String customerId, String actionId) {
        try {
            ReviewActionStateResult result = restClient.post()
                    .uri("/v1/customers/{customerId}/review-actions/{actionId}", customerId, actionId)
                    .retrieve()
                    .body(ReviewActionStateResult.class);
            return result != null ? result : reviewActionsUnavailable(customerId);
        } catch (RestClientException ex) {
            return reviewActionsUnavailable(customerId);
        }
    }

    private PredictionResult unavailable() {
        return new PredictionResult(
                "failed",
                "xgb-credit-v1",
                null,
                Map.of(),
                null,
                null,
                List.of(),
                List.of(),
                "AI_SERVICE_UNAVAILABLE"
        );
    }

    private DocumentExtractionResult documentUnavailable() {
        return new DocumentExtractionResult(
                "failed",
                null,
                null,
                null,
                null,
                "doc-extract-demo-v1",
                null,
                null,
                null,
                List.of(),
                List.of(),
                List.of(),
                "AI_DOCUMENT_SERVICE_UNAVAILABLE"
        );
    }

    private RagTraceResponse ragUnavailable(String traceId) {
        return new RagTraceResponse(
                traceId,
                null,
                null,
                null,
                null,
                Map.of(),
                List.of(),
                List.of(),
                null,
                true,
                "AI_RAG_SERVICE_UNAVAILABLE"
        );
    }

    private RagSearchResponse ragSearchUnavailable(String customerId, String query) {
        return new RagSearchResponse(
                query,
                customerId,
                "failed",
                new RagAnswer(
                        "INSUFFICIENT_EVIDENCE",
                        "RAG 검색 서비스를 사용할 수 없습니다.",
                        "AI 서비스 연결 또는 검색 인덱스를 확인해야 합니다.",
                        List.of(),
                        List.of(),
                        List.of()
                ),
                List.of(),
                Map.of(),
                true,
                "AI_RAG_SEARCH_SERVICE_UNAVAILABLE"
        );
    }

    private ReviewDraftResult reviewDraftUnavailable() {
        return new ReviewDraftResult(
                null,
                List.of(),
                List.of(),
                List.of(),
                List.of(),
                List.of(),
                "draft",
                "AI_REVIEW_DRAFT_SERVICE_UNAVAILABLE"
        );
    }

    private AuditTrailResult auditUnavailable(String customerId) {
        return new AuditTrailResult(
                customerId,
                "failed",
                List.of(),
                "AI_AUDIT_SERVICE_UNAVAILABLE"
        );
    }

    private ReviewActionStateResult reviewActionsUnavailable(String customerId) {
        return new ReviewActionStateResult(
                customerId,
                "failed",
                "failed",
                true,
                List.of(),
                null,
                null,
                null,
                "AI_REVIEW_ACTION_SERVICE_UNAVAILABLE"
        );
    }
}
