package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

public record DocumentFieldResult(
        String name,
        @JsonProperty("display_name") String displayName,
        Object value,
        Double confidence,
        Integer page,
        @JsonProperty("evidence_text") String evidenceText,
        List<Integer> bbox,
        @JsonProperty("bbox_format") String bboxFormat,
        @JsonProperty("requires_review") Boolean requiresReview
) {
}
