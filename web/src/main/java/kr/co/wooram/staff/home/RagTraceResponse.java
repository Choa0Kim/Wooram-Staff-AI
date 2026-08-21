package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

public record RagTraceResponse(
        @JsonProperty("trace_id") String traceId,
        @JsonProperty("created_at") String createdAt,
        String query,
        String category,
        @JsonProperty("expected_status") String expectedStatus,
        @JsonProperty("retrieval_policy") Map<String, Object> retrievalPolicy,
        @JsonProperty("hybrid_candidates") List<RagCitation> hybridCandidates,
        @JsonProperty("final_evidence") List<RagCitation> finalEvidence,
        RagAnswer answer,
        @JsonProperty("human_review_required") Boolean humanReviewRequired,
        @JsonProperty("error_code") String errorCode
) {
    public boolean available() {
        return errorCode == null;
    }
}
