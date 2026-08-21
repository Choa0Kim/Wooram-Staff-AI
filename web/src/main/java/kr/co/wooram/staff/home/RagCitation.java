package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;

public record RagCitation(
        @JsonProperty("chunk_id") String chunkId,
        @JsonProperty("document_id") String documentId,
        @JsonProperty("document_title") String documentTitle,
        @JsonProperty("source_type") String sourceType,
        @JsonProperty("page_start") Integer pageStart,
        @JsonProperty("page_end") Integer pageEnd,
        String section,
        Double score,
        @JsonProperty("text_preview") String textPreview
) {
}
