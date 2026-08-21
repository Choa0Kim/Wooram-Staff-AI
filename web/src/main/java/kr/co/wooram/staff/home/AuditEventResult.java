package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

public record AuditEventResult(
        @JsonProperty("event_id") String eventId,
        @JsonProperty("event_type") String eventType,
        @JsonProperty("customer_id") String customerId,
        String actor,
        @JsonProperty("occurred_at") String occurredAt,
        String summary,
        @JsonProperty("evidence_refs") List<String> evidenceRefs,
        Map<String, Object> metadata
) {
}
