package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;

public record DocumentComparisonResult(
        @JsonProperty("field_name") String fieldName,
        @JsonProperty("document_value") Object documentValue,
        @JsonProperty("system_value") Object systemValue,
        String status,
        String message
) {
}
