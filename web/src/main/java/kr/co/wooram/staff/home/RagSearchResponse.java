package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

public record RagSearchResponse(
        String query,
        @JsonProperty("customer_id") String customerId,
        @JsonProperty("retrieval_mode") String retrievalMode,
        RagAnswer answer,
        @JsonProperty("final_evidence") List<RagCitation> finalEvidence,
        @JsonProperty("retrieval_policy") Map<String, Object> retrievalPolicy,
        @JsonProperty("human_review_required") Boolean humanReviewRequired,
        @JsonProperty("error_code") String errorCode
) {
    public boolean available() {
        return errorCode == null;
    }
}
