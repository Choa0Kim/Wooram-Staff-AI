package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

public record ReviewActionStateResult(
        @JsonProperty("customer_id") String customerId,
        String status,
        @JsonProperty("current_state") String currentState,
        @JsonProperty("human_review_required") Boolean humanReviewRequired,
        @JsonProperty("available_actions") List<ReviewActionOptionResult> availableActions,
        @JsonProperty("last_action_id") String lastActionId,
        @JsonProperty("last_action_label") String lastActionLabel,
        @JsonProperty("last_action_at") String lastActionAt,
        @JsonProperty("error_code") String errorCode
) {
    public boolean successful() {
        return "success".equals(status);
    }
}
