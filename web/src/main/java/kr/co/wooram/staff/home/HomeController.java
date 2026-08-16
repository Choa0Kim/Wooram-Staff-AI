package kr.co.wooram.staff.home;

import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;

@Controller
public class HomeController {
    private final AiClient aiClient;
    private final StaffCaseService staffCaseService;

    public HomeController(AiClient aiClient, StaffCaseService staffCaseService) {
        this.aiClient = aiClient;
        this.staffCaseService = staffCaseService;
    }

    @GetMapping("/")
    public String home(Model model) {
        return customerDetail("C001", model);
    }

    @GetMapping("/staff/customers/{customerId}")
    public String customerDetail(@PathVariable String customerId, Model model) {
        String normalizedCustomerId = staffCaseService.normalizeCustomerId(customerId);
        StaffDashboardMetrics metrics = staffCaseService.dashboardMetrics();

        model.addAttribute("customerId", normalizedCustomerId);
        model.addAttribute("prediction", aiClient.getPrediction(normalizedCustomerId));
        model.addAttribute("documentExtraction", aiClient.getLatestDocumentExtraction(normalizedCustomerId));
        model.addAttribute("staffCases", staffCaseService.staffCases(normalizedCustomerId));
        model.addAttribute("selectedCase", staffCaseService.selectedCase(normalizedCustomerId));
        model.addAttribute("pendingCount", metrics.pendingCount());
        model.addAttribute("missingDocsCount", metrics.missingDocsCount());
        model.addAttribute("highRiskCount", metrics.highRiskCount());
        model.addAttribute("completedCount", metrics.completedCount());
        return "staff-home";
    }
}
