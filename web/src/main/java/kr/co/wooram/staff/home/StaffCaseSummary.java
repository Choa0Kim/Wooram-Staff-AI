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
        String creditGrade,
        Double confidence,
        boolean selected
) {
}
