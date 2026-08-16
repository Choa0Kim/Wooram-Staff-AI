package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

public record DocumentExtractionResult(
        String status,
        @JsonProperty("document_id") String documentId,
        @JsonProperty("document_type") String documentType,
        @JsonProperty("document_name") String documentName,
        @JsonProperty("customer_id") String customerId,
        @JsonProperty("extraction_model_version") String extractionModelVersion,
        @JsonProperty("source_scope") String sourceScope,
        @JsonProperty("storage_policy") String storagePolicy,
        @JsonProperty("prompt_injection_risk") Boolean promptInjectionRisk,
        List<DocumentFieldResult> fields,
        List<DocumentComparisonResult> comparisons,
        @JsonProperty("security_flags") List<String> securityFlags,
        @JsonProperty("error_code") String errorCode
) {
    public boolean successful() {
        return "success".equals(status);
    }
}
