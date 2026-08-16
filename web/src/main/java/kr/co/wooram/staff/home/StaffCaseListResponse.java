package kr.co.wooram.staff.home;

import java.util.List;

public record StaffCaseListResponse(
        StaffDashboardMetrics metrics,
        List<StaffCaseSummary> cases
) {
}
