package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

@JsonIgnoreProperties(ignoreUnknown = true)
public record ShapFactor(
        @JsonProperty("feature_name") String featureName,
        @JsonProperty("display_name") String displayName,
        @JsonProperty("feature_value") Object featureValue,
        @JsonProperty("shap_value") Double shapValue,
        String direction,
        Boolean actionable
) {
}
