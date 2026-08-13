package kr.co.wooram.staff.home;

import java.util.List;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;

@Controller
public class HomeController {
    private static final List<DemoCustomer> DEMO_CUSTOMERS = List.of(
            new DemoCustomer("C001", "김우람", "정상 검토", "통신비와 구독 이력이 안정적인 기본 케이스"),
            new DemoCustomer("C002", "이도윤", "연체 리스크", "최근 연체와 통신비 지연 납부가 확인된 케이스"),
            new DemoCustomer("C003", "박서연", "안정 납부", "공과금 자동이체와 통신비 납부 안정성이 높은 케이스")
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
        return "staff-home";
    }

    private List<StaffCase> staffCases(String selectedCustomerId) {
        return DEMO_CUSTOMERS.stream()
                .map(customer -> {
                    PredictionResult prediction = aiClient.getPrediction(customer.id());
                    return new StaffCase(
                            customer.id(),
                            customer.name(),
                            customer.status(),
                            customer.summary(),
                            prediction.creditGrade(),
                            prediction.confidence(),
                            customer.id().equals(selectedCustomerId)
                    );
                })
                .toList();
    }

    private record DemoCustomer(String id, String name, String status, String summary) {
    }

    public record StaffCase(
            String id,
            String name,
            String status,
            String summary,
            String creditGrade,
            Double confidence,
            boolean selected
    ) {
    }
}
