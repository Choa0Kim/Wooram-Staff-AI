package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;

public record ReviewActionOptionResult(
        @JsonProperty("action_id") String actionId,
        @JsonProperty("action_type") String actionType,
        String label,
        @JsonProperty("status_after_action") String statusAfterAction,
        Boolean enabled,
        @JsonProperty("requires_human_confirmation") Boolean requiresHumanConfirmation,
        String reason
) {
}
