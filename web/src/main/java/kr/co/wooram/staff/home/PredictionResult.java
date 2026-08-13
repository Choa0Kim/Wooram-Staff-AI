package kr.co.wooram.staff.home;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

@JsonIgnoreProperties(ignoreUnknown = true)
public record PredictionResult(
        String status,
        @JsonProperty("model_version") String modelVersion,
        @JsonProperty("credit_grade") String creditGrade,
        @JsonProperty("class_probabilities") Map<String, Double> classProbabilities,
        Double confidence,
        @JsonProperty("explained_class") String explainedClass,
        @JsonProperty("positive_factors") List<ShapFactor> positiveFactors,
        @JsonProperty("negative_factors") List<ShapFactor> negativeFactors,
        @JsonProperty("error_code") String errorCode
) {
    public boolean successful() {
        return "success".equals(status);
    }
}
