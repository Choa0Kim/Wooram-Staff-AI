package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

public record ReviewDraftResult(
        String summary,
        @JsonProperty("model_factors") List<String> modelFactors,
        @JsonProperty("missing_items") List<String> missingItems,
        List<String> conflicts,
        @JsonProperty("policy_citations") List<String> policyCitations,
        @JsonProperty("recommended_questions") List<String> recommendedQuestions,
        String status,
        @JsonProperty("error_code") String errorCode
) {
    public boolean available() {
        return errorCode == null;
    }
}
