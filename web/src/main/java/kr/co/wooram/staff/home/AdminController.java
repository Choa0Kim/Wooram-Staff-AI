package kr.co.wooram.staff.home;

import java.util.List;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;

@Controller
public class AdminController {
    private final AiClient aiClient;
    private final StaffCaseService staffCaseService;

    public AdminController(AiClient aiClient, StaffCaseService staffCaseService) {
        this.aiClient = aiClient;
        this.staffCaseService = staffCaseService;
    }

    @GetMapping("/admin")
    public String adminDashboard(Model model) {
        StaffDashboardMetrics metrics = staffCaseService.dashboardMetrics();
        AuditTrailResult auditTrail = aiClient.getAuditTrail("C002");

        model.addAttribute("metrics", metrics);
        model.addAttribute("staffCases", staffCaseService.staffCases("C002"));
        model.addAttribute("auditTrail", auditTrail);
        model.addAttribute("modelSummary", new ModelOpsSummary(
                "wooram-credit-baseline",
                "demo-contract-v1",
                "monitoring",
                "2026-08-21",
                "API contract tests passed; real model validation pending"
        ));
        model.addAttribute("ragSummary", new RagOpsSummary(
                "wooram_evidence_bge_m3_v1",
                "BAAI/bge-m3",
                127,
                "Top1 17/19 with cross-encoder rerank",
                "re-index via CI/CD pipeline only"
        ));
        model.addAttribute("opsSignals", List.of(
                new OpsSignal("Prediction monitoring", "recent demo predictions", "3 cases tracked"),
                new OpsSignal("Low-confidence queue", "manual review", "1 case"),
                new OpsSignal("PII guard", "sensitive query refusal", "enabled"),
                new OpsSignal("RAG governance", "approved corpus only", "7 documents")
        ));
        return "admin-dashboard";
    }

    public record ModelOpsSummary(
            String modelId,
            String version,
            String status,
            String lastValidatedAt,
            String validationNote
    ) {
    }

    public record RagOpsSummary(
            String collectionName,
            String embeddingModel,
            int chunkCount,
            String latestEval,
            String changePolicy
    ) {
    }

    public record OpsSignal(String name, String category, String value) {
    }
}
