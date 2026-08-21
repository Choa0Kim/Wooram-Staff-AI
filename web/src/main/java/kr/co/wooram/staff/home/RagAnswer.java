package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

public record RagAnswer(
        @JsonProperty("answer_status") String answerStatus,
        String answer,
        String reason,
        @JsonProperty("matched_terms") List<String> matchedTerms,
        @JsonProperty("used_chunk_ids") List<String> usedChunkIds,
        List<RagCitation> citations
) {
}
