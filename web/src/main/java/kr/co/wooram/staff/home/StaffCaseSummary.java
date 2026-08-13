package kr.co.wooram.staff.home;

public record StaffCaseSummary(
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
        java.util.List<String> missingFields,
        java.util.List<String> conflictFields,
        String creditGrade,
        Double confidence,
        boolean selected
) {
}
