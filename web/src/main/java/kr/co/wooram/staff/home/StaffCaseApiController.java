package kr.co.wooram.staff.home;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * Read-only JSON view of the staff case data the Thymeleaf pages already render.
 * Kept separate from {@link HomeController}, which returns views.
 */
@RestController
@RequestMapping("/api/v1/staff/cases")
public class StaffCaseApiController {
    private static final String DEFAULT_CUSTOMER_ID = "C001";

    private final StaffCaseService staffCaseService;

    public StaffCaseApiController(StaffCaseService staffCaseService) {
        this.staffCaseService = staffCaseService;
    }

    @GetMapping
    public StaffCaseListResponse cases() {
        // The list has no selected customer, so it mirrors what "/" renders.
        return new StaffCaseListResponse(
                staffCaseService.dashboardMetrics(),
                staffCaseService.staffCases(DEFAULT_CUSTOMER_ID)
        );
    }

    @GetMapping("/{customerId}")
    public ResponseEntity<StaffCaseSummary> caseDetail(@PathVariable String customerId) {
        return staffCaseService.findCase(customerId)
                .map(ResponseEntity::ok)
                .orElseGet(() -> ResponseEntity.notFound().build());
    }
}
