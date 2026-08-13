package kr.co.wooram.staff.home;

import java.util.List;
import java.util.Map;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;

@Component
public class AiClient {
    private final RestClient restClient;

    public AiClient(@Value("${wooram.ai-base-url}") String aiBaseUrl) {
        this.restClient = RestClient.builder()
                .baseUrl(aiBaseUrl)
                .build();
    }

    public PredictionResult getPrediction(String customerId) {
        try {
            PredictionResult result = restClient.get()
                    .uri("/v1/customers/{customerId}/prediction", customerId)
                    .retrieve()
                    .body(PredictionResult.class);
            return result != null ? result : unavailable();
        } catch (RestClientException ex) {
            return unavailable();
        }
    }

    private PredictionResult unavailable() {
        return new PredictionResult(
                "failed",
                "xgb-credit-v1",
                null,
                Map.of(),
                null,
                null,
                List.of(),
                List.of(),
                "AI_SERVICE_UNAVAILABLE"
        );
    }
}
