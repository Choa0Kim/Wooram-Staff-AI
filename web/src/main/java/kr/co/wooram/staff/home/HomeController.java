package kr.co.wooram.staff.home;

import java.util.List;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;

@Controller
public class HomeController {
    private static final List<DemoCustomer> DEMO_CUSTOMERS = List.of(
            new DemoCustomer("C001", "김우람", "정상 검토", "서류 정상", "낮음", "김담당", "오늘 10:12",
                    "통신비와 구독 이력이 안정적인 기본 케이스"),
            new DemoCustomer("C002", "이도윤", "추가 확인", "서류 미비", "높음", "박심사", "오늘 09:40",
                    "최근 연체와 통신비 지연 납부가 확인된 케이스"),
            new DemoCustomer("C003", "박서연", "AI 분석 완료", "서류 정상", "낮음", "최리뷰", "어제 17:05",
                    "공과금 자동이체와 통신비 납부 안정성이 높은 케이스")
    );

    private final AiClient aiClient;

    public HomeController(AiClient aiClient) {
        this.aiClient = aiClient;
    }

    @GetMapping("/")
    public String home(Model model) {
        return customerDetail("C001", model);
    }

    @GetMapping("/staff/customers/{customerId}")
    public String customerDetail(@PathVariable String customerId, Model model) {
        String normalizedCustomerId = customerId.toUpperCase();
        model.addAttribute("customerId", normalizedCustomerId);
        model.addAttribute("prediction", aiClient.getPrediction(normalizedCustomerId));
        model.addAttribute("staffCases", staffCases(normalizedCustomerId));
        model.addAttribute("selectedCase", selectedCase(normalizedCustomerId));
        model.addAttribute("pendingCount", 3);
        model.addAttribute("missingDocsCount", 1);
        model.addAttribute("highRiskCount", 1);
        model.addAttribute("completedCount", 1);
        return "staff-home";
    }

    private List<StaffCase> staffCases(String selectedCustomerId) {
        return DEMO_CUSTOMERS.stream()
                .map(customer -> {
                    PredictionResult prediction = aiClient.getPrediction(customer.id());
                    return new StaffCase(
                            customer.id(),
                            customer.name(),
                            customer.reviewStatus(),
                            customer.documentStatus(),
                            customer.riskLevel(),
                            customer.owner(),
                            customer.updatedAt(),
                            customer.summary(),
                            prediction.creditGrade(),
                            prediction.confidence(),
                            customer.id().equals(selectedCustomerId)
                    );
                })
                .toList();
    }

    private StaffCase selectedCase(String selectedCustomerId) {
        return staffCases(selectedCustomerId).stream()
                .filter(StaffCase::selected)
                .findFirst()
                .orElseGet(() -> staffCases("C001").get(0));
    }

    private record DemoCustomer(
            String id,
            String name,
            String reviewStatus,
            String documentStatus,
            String riskLevel,
            String owner,
            String updatedAt,
            String summary
    ) {
    }

    public record StaffCase(
            String id,
            String name,
            String reviewStatus,
            String documentStatus,
            String riskLevel,
            String owner,
            String updatedAt,
            String summary,
            String creditGrade,
            Double confidence,
            boolean selected
    ) {
    }
}
