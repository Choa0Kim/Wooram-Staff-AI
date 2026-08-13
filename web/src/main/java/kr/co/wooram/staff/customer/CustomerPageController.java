package kr.co.wooram.staff.customer;

import java.util.List;
import kr.co.wooram.staff.home.AiClient;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;

@Controller
public class CustomerPageController {
    private final AiClient aiClient;

    public CustomerPageController(AiClient aiClient) {
        this.aiClient = aiClient;
    }

    @GetMapping("/customer")
    public String customerHome(Model model) {
        model.addAttribute("customerName", "김우람");
        return "customer/index";
    }

    @GetMapping("/customer/dashboard")
    public String dashboard(Model model) {
        model.addAttribute("avgCci", 712);
        model.addAttribute("thinRate", "38%");
        model.addAttribute("coverageQ", "2025 Q2");
        model.addAttribute("riskShare", "21%");
        model.addAttribute("trend", List.of(705, 707, 709, 710, 712, 713, 711, 712));
        return "customer/dashboard";
    }

    @GetMapping("/customer/score")
    public String score(Model model) {
        return scoreByUserId("C001", model);
    }

    @GetMapping("/customer/score/{userId}")
    public String scoreByUserId(@PathVariable String userId, Model model) {
        model.addAttribute("userId", userId);
        model.addAttribute("score", scoreFor(userId));
        model.addAttribute("factors", List.of(
                new ScoreFactor("정기 결제 안정성", 82),
                new ScoreFactor("통신비 납부 이력", 76),
                new ScoreFactor("구독 서비스 지속성", 68),
                new ScoreFactor("연체 리스크", 42)
        ));
        return "customer/score";
    }

    @GetMapping("/customer/report")
    public String report(Model model) {
        return reportByCustomerId("C001", model);
    }

    @GetMapping("/customer/report/{customerId}")
    public String reportByCustomerId(@PathVariable String customerId, Model model) {
        model.addAttribute("customerName", customerName(customerId));
        model.addAttribute("customerId", customerId.toUpperCase());
        model.addAttribute("prediction", aiClient.getPrediction(customerId));
        return "customer/report";
    }

    @GetMapping("/customer/chatbot")
    public String chatbot(Model model) {
        model.addAttribute("customerName", "김우람");
        return "customer/chatbot";
    }

    @GetMapping("/customer/simulate")
    public String simulate() {
        return "customer/simulate";
    }

    public record ScoreFactor(String name, int value) {
    }

    private String customerName(String customerId) {
        return switch (customerId.toUpperCase()) {
            case "C002" -> "이도윤";
            case "C003" -> "박서연";
            default -> "김우람";
        };
    }

    private int scoreFor(String userId) {
        return switch (userId.toUpperCase()) {
            case "C002" -> 610;
            case "C003" -> 760;
            default -> 690;
        };
    }
}
