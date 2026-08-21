package kr.co.wooram.staff.home;

import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestParam;

@Controller
public class HomeController {
    private static final String DEMO_RAG_TRACE_ID = "rag-trace-supported-dsr-formula";

    private final AiClient aiClient;
    private final StaffCaseService staffCaseService;

    public HomeController(AiClient aiClient, StaffCaseService staffCaseService) {
        this.aiClient = aiClient;
        this.staffCaseService = staffCaseService;
    }

    @GetMapping("/")
    public String home(Model model) {
        return customerDetailView("C001", "customers", null, model);
    }

    @GetMapping("/staff/customers/{customerId}")
    public String customerDetail(
            @PathVariable String customerId,
            @RequestParam(name = "ragQuery", required = false) String ragQuery,
            Model model
    ) {
        return customerDetailView(customerId, "customers", ragQuery, model);
    }

    @GetMapping("/staff/customers/{customerId}/{view}")
    public String customerDetailView(
            @PathVariable String customerId,
            @PathVariable String view,
            @RequestParam(name = "ragQuery", required = false) String ragQuery,
            Model model
    ) {
        String normalizedCustomerId = staffCaseService.normalizeCustomerId(customerId);
        String activeView = normalizeView(view);
        String selectedRagQuery = normalizeRagQuery(ragQuery);
        StaffDashboardMetrics metrics = staffCaseService.dashboardMetrics();

        model.addAttribute("customerId", normalizedCustomerId);
        model.addAttribute("activeView", activeView);
        model.addAttribute("prediction", aiClient.getPrediction(normalizedCustomerId));
        model.addAttribute("documentExtraction", aiClient.getLatestDocumentExtraction(normalizedCustomerId));
        model.addAttribute("ragTrace", aiClient.getRagTrace(DEMO_RAG_TRACE_ID));
        model.addAttribute("ragSearch", aiClient.searchRag(normalizedCustomerId, selectedRagQuery));
        model.addAttribute("ragQuery", selectedRagQuery);
        model.addAttribute("reviewDraft", aiClient.getReviewDraft(normalizedCustomerId));
        model.addAttribute("reviewActions", aiClient.getReviewActions(normalizedCustomerId));
        model.addAttribute("staffCases", staffCaseService.staffCases(normalizedCustomerId));
        model.addAttribute("selectedCase", staffCaseService.selectedCase(normalizedCustomerId));
        model.addAttribute("pendingCount", metrics.pendingCount());
        model.addAttribute("missingDocsCount", metrics.missingDocsCount());
        model.addAttribute("highRiskCount", metrics.highRiskCount());
        model.addAttribute("completedCount", metrics.completedCount());
        return "staff-home";
    }

    @PostMapping("/staff/customers/{customerId}/review-actions/{actionId}")
    public String submitReviewAction(
            @PathVariable String customerId,
            @PathVariable String actionId
    ) {
        String normalizedCustomerId = staffCaseService.normalizeCustomerId(customerId);
        aiClient.submitReviewAction(normalizedCustomerId, actionId);
        return "redirect:/staff/customers/" + normalizedCustomerId + "/review";
    }

    private String normalizeRagQuery(String ragQuery) {
        if (ragQuery == null || ragQuery.isBlank()) {
            return "DSR 산출방식은 무엇인가?";
        }
        return ragQuery.strip();
    }

    private String normalizeView(String view) {
        if (view == null || view.isBlank()) {
            return "customers";
        }
        return switch (view.strip().toLowerCase()) {
            case "documents" -> "documents";
            case "rag" -> "rag";
            case "review" -> "review";
            case "model" -> "model";
            default -> "customers";
        };
    }
}
