package kr.co.wooram.staff.home;

import java.util.List;
import java.util.Optional;
import org.springframework.stereotype.Service;

@Service
public class StaffCaseService {
    private static final String DEFAULT_CUSTOMER_ID = "C001";

    private static final List<DemoCustomer> DEMO_CUSTOMERS = List.of(
            new DemoCustomer("C001", "김우람", "정상 검토", "서류 정상", "낮음", "김담당", "오늘 10:12",
                    "통신비와 구독 이력이 안정적인 기본 케이스",
                    "대출신청서_C001.pdf", "추출 완료", "없음", List.of(), List.of()),
            new DemoCustomer("C002", "이도윤", "추가 확인", "서류 미비", "높음", "박심사", "오늘 09:40",
                    "최근 연체와 통신비 지연 납부가 확인된 케이스",
                    "대출신청서_C002.pdf", "확인 필요", "연소득 누락 및 희망 대출금 불일치", List.of("연소득"), List.of("희망 대출금")),
            new DemoCustomer("C003", "박서연", "AI 분석 완료", "서류 정상", "낮음", "최리뷰", "어제 17:05",
                    "공과금 자동이체와 통신비 납부 안정성이 높은 케이스",
                    "대출신청서_C003.pdf", "추출 완료", "없음", List.of(), List.of())
    );

    private final AiClient aiClient;

    public StaffCaseService(AiClient aiClient) {
        this.aiClient = aiClient;
    }

    public String normalizeCustomerId(String customerId) {
        if (customerId == null || customerId.isBlank()) {
            return DEFAULT_CUSTOMER_ID;
        }
        return customerId.toUpperCase();
    }

    public List<StaffCaseSummary> staffCases(String selectedCustomerId) {
        String normalizedSelectedCustomerId = normalizeCustomerId(selectedCustomerId);
        return DEMO_CUSTOMERS.stream()
                .map(customer -> toSummary(customer, normalizedSelectedCustomerId))
                .toList();
    }

    public StaffCaseSummary selectedCase(String selectedCustomerId) {
        String normalizedSelectedCustomerId = normalizeCustomerId(selectedCustomerId);
        return staffCases(normalizedSelectedCustomerId).stream()
                .filter(StaffCaseSummary::selected)
                .findFirst()
                .orElseGet(() -> staffCases(DEFAULT_CUSTOMER_ID).get(0));
    }

    /**
     * Unlike {@link #selectedCase}, this reports absence instead of falling back
     * to the default customer. The staff page wants the fallback; an API must
     * not answer an unknown customer ID with someone else's case.
     */
    public Optional<StaffCaseSummary> findCase(String customerId) {
        String normalizedCustomerId = normalizeCustomerId(customerId);
        return staffCases(normalizedCustomerId).stream()
                .filter(summary -> summary.id().equals(normalizedCustomerId))
                .findFirst();
    }

    public StaffDashboardMetrics dashboardMetrics() {
        long missingDocsCount = DEMO_CUSTOMERS.stream()
                .filter(customer -> "서류 미비".equals(customer.documentStatus()))
                .count();
        long highRiskCount = DEMO_CUSTOMERS.stream()
                .filter(customer -> "높음".equals(customer.riskLevel()))
                .count();
        long completedCount = DEMO_CUSTOMERS.stream()
                .filter(customer -> "AI 분석 완료".equals(customer.reviewStatus()))
                .count();

        return new StaffDashboardMetrics(
                DEMO_CUSTOMERS.size(),
                (int) missingDocsCount,
                (int) highRiskCount,
                (int) completedCount
        );
    }

    private StaffCaseSummary toSummary(DemoCustomer customer, String selectedCustomerId) {
        PredictionResult prediction = aiClient.getPrediction(customer.id());
        return new StaffCaseSummary(
                customer.id(),
                customer.name(),
                customer.reviewStatus(),
                customer.documentStatus(),
                customer.riskLevel(),
                customer.owner(),
                customer.updatedAt(),
                customer.summary(),
                customer.documentName(),
                customer.extractionStatus(),
                customer.documentIssue(),
                customer.missingFields(),
                customer.conflictFields(),
                prediction.creditGrade(),
                prediction.confidence(),
                customer.id().equals(selectedCustomerId)
        );
    }

    private record DemoCustomer(
            String id,
            String name,
            String reviewStatus,
            String documentStatus,
            String riskLevel,
            String owner,
            String updatedAt,
            String summary,
            String documentName,
            String extractionStatus,
            String documentIssue,
            List<String> missingFields,
            List<String> conflictFields
    ) {
    }
}
