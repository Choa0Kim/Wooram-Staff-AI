from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .contracts import AuditEvent, ReviewActionOption, ReviewActionStateResponse
from .documents import latest_document_extraction


@dataclass
class SubmittedReviewAction:
    action_id: str
    action_type: str
    label: str
    status_after_action: str
    submitted_at: str


_SUBMITTED_ACTIONS: dict[str, SubmittedReviewAction] = {}


def build_demo_review_action_state(customer_id: str) -> ReviewActionStateResponse:
    actions = available_actions_for(customer_id)
    submitted = _SUBMITTED_ACTIONS.get(customer_id)

    return ReviewActionStateResponse(
        customer_id=customer_id,
        status="success",
        current_state=submitted.status_after_action if submitted else "draft_ready",
        human_review_required=True,
        available_actions=actions,
        last_action_id=submitted.action_id if submitted else None,
        last_action_label=submitted.label if submitted else None,
        last_action_at=submitted.submitted_at if submitted else None,
    )


def submit_review_action(customer_id: str, action_id: str) -> ReviewActionStateResponse:
    actions = available_actions_for(customer_id)
    action = next((candidate for candidate in actions if candidate.action_id == action_id), None)
    if action is None:
        return failed_action_state(customer_id, "UNKNOWN_REVIEW_ACTION")
    if not action.enabled:
        return failed_action_state(customer_id, "REVIEW_ACTION_DISABLED")

    _SUBMITTED_ACTIONS[customer_id] = SubmittedReviewAction(
        action_id=action.action_id,
        action_type=action.action_type,
        label=action.label,
        status_after_action=action.status_after_action,
        submitted_at=now_iso(),
    )
    return build_demo_review_action_state(customer_id)


def review_action_audit_events(customer_id: str) -> list[AuditEvent]:
    submitted = _SUBMITTED_ACTIONS.get(customer_id)
    if submitted is None:
        return []
    return [
        AuditEvent(
            event_id=f"audit-{customer_id}-action-001",
            event_type="REVIEW_ACTION_SUBMITTED",
            customer_id=customer_id,
            actor="staff-demo-user",
            occurred_at=submitted.submitted_at,
            summary=f"직원이 '{submitted.label}' 액션을 제출했고 상태가 {submitted.status_after_action}(으)로 변경됐다.",
            evidence_refs=[f"review-action:{customer_id}:{submitted.action_id}"],
            metadata={
                "action_id": submitted.action_id,
                "action_type": submitted.action_type,
                "status_after_action": submitted.status_after_action,
                "final_decision_automated": False,
            },
        )
    ]


def available_actions_for(customer_id: str) -> list[ReviewActionOption]:
    document = latest_document_extraction(customer_id)
    # Fail closed (D-036): no readable document, or a document that tries to steer the review,
    # is a document issue. Without this, an empty comparison list would enable acceptance.
    has_document_issue = (
        document.status != "success"
        or bool(document.prompt_injection_risk)
        or any(
            comparison.status in {"missing", "mismatch", "low_confidence", "requires_review"}
            for comparison in document.comparisons
        )
    )

    return [
        ReviewActionOption(
            action_id="accept-draft",
            action_type="ACCEPT_DRAFT",
            label="검토 초안 확인 완료",
            status_after_action="draft_accepted",
            enabled=not has_document_issue,
            reason=(
                "문서 비교 이슈가 없어 직원 확인 후 초안을 완료 처리할 수 있습니다."
                if not has_document_issue
                else "문서 누락 또는 불일치가 있어 추가 확인 전 완료 처리를 막습니다."
            ),
        ),
        ReviewActionOption(
            action_id="request-documents",
            action_type="REQUEST_DOCUMENTS",
            label="추가 서류 요청",
            status_after_action="documents_requested",
            enabled=has_document_issue,
            reason=(
                "누락 또는 불일치 항목이 있어 고객에게 보완 서류를 요청할 수 있습니다."
                if has_document_issue
                else "현재 문서 비교 이슈가 없어 보완 서류 요청은 비활성화합니다."
            ),
        ),
        ReviewActionOption(
            action_id="save-memo",
            action_type="SAVE_MEMO",
            label="검토 메모 저장",
            status_after_action="memo_saved",
            enabled=True,
            reason="직원 판단 근거와 확인 사항을 메모로 남길 수 있습니다.",
        ),
    ]


def failed_action_state(customer_id: str, error_code: str) -> ReviewActionStateResponse:
    return ReviewActionStateResponse(
        customer_id=customer_id,
        status="failed",
        current_state="failed",
        human_review_required=True,
        available_actions=[],
        error_code=error_code,
    )


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
