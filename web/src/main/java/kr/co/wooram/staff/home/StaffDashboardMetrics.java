package kr.co.wooram.staff.home;

public record StaffDashboardMetrics(
        int pendingCount,
        int missingDocsCount,
        int highRiskCount,
        int completedCount
) {
}
