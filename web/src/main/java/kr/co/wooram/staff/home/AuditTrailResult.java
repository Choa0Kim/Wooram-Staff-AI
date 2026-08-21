package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

public record AuditTrailResult(
        @JsonProperty("customer_id") String customerId,
        String status,
        List<AuditEventResult> events,
        @JsonProperty("error_code") String errorCode
) {
    public boolean successful() {
        return "success".equals(status);
    }
}
