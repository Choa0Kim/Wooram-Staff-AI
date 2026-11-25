"""Display labels for the 72 legacy model features, with where each label came from.

label_source values:
- legacy_spending_category_map: copied from the legacy report's SPENDING_CATEGORY_MAP,
  https://github.com/Fisa5th-AI-Final-Wooram/LLM.git @ 3c658ba,
  app/pipelines/line4_report.py:186-198
- column_name: the feature name is already Korean; underscores become spaces
- translated_field_meaning: a translation of the field's meaning (LendingClub-style
  credit fields, housing and purpose indicators); not taken from a project file
- unverified_code: meaning not confirmed anywhere in the sources; shown as the raw code

Sensitive attributes are shown, never hidden, and carry a visible label.
"""
from __future__ import annotations

from dataclasses import dataclass

SENSITIVE_SUFFIX = " (민감 속성)"
UNVERIFIED_SUFFIX = " (의미 미확인)"


@dataclass(frozen=True)
class FeatureLabel:
    label: str
    label_source: str
    sensitive: bool = False


_SPENDING = {
    "FUNITR_AM": "가구", "APPLNC_AM": "가전", "HLTHFS_AM": "건강식품",
    "BLDMNG_AM": "건물및시설관리", "ARCHIT_AM": "건축자재", "OPTIC_AM": "광학제품",
    "AGRICTR_AM": "농업", "LEISURE_S_AM": "레져업소", "LEISURE_P_AM": "레져용품",
    "CULTURE_AM": "문화/취미", "SANIT_AM": "보건/위생", "INSU_AM": "보험",
    "OFFCOM_AM": "사무통신", "BOOK_AM": "서적/문구", "RPR_AM": "수리서비스",
    "HOTEL_AM": "숙박", "GOODS_AM": "신변잡화", "TRVL_AM": "여행업",
    "FUEL_AM": "연료판매", "SVC_AM": "용역서비스", "DISTBNP_AM": "유통업비영리",
    "DISTBP_AM": "유통업영리", "GROCERY_AM": "음식료품", "HOS_AM": "의료기관",
    "CLOTH_AM": "의류", "RESTRNT_AM": "음식점", "AUTOMNT_AM": "자동차정비",
    "AUTOSL_AM": "자동차판매", "KITWR_AM": "주방용품", "FABRIC_AM": "직물",
    "ACDM_AM": "학원", "MBRSHOP_AM": "회원제형태업소",
}

_KOREAN_COLUMNS = [
    "신용_소비_비중", "체크_소비_비중", "월평균_통신비_금액", "분기_통신비_연체횟수",
    "학자금_대출금액", "학자금_연체횟수_분기", "학자금_연체_잔액", "소액결제_사용횟수",
    "소액결제_사용금액", "정기구독_갯수", "정기구독_금액", "SNS_사용횟수_Z", "쇼핑_서비스_사용일수",
]

_TRANSLATED = {
    "TOT_USE_AM": "카드 총 이용금액",
    "LIFE_STAGE_ORDINAL": "생애주기 단계",
    "LC_loan_amnt": "대출 신청 금액",
    "LC_TERM_NUM": "대출 기간(개월)",
    "LC_dti": "부채상환비율(DTI)",
    "EMP_LENGTH_NUM": "근속 연수",
    "LC_open_acc": "개설 신용계좌 수",
    "LC_num_rev_accts": "리볼빙 계좌 수",
    "LC_revol_bal": "리볼빙 잔액",
    "LC_revol_util": "리볼빙 한도 이용률",
    "LC_bc_util": "카드 한도 이용률",
    "LC_delinq_2yrs": "최근 2년 연체 횟수",
    "LC_pub_rec": "공공 부정기록 건수",
    "LC_inq_last_6mths": "최근 6개월 신용조회 수",
    "LC_mths_since_last_delinq": "마지막 연체 후 경과 개월",
    "LC_mths_since_last_record": "마지막 공공기록 후 경과 개월",
    "LC_annual_inc": "연소득",
    "HO_MORTGAGE": "주거 형태: 주택담보대출",
    "HO_OWN": "주거 형태: 자가",
    "HO_RENT": "주거 형태: 임차",
    "PURPOSE_debt_consolidation": "대출 목적: 부채 통합",
    "PURPOSE_other": "대출 목적: 기타(other)",
}

CATALOG: dict[str, FeatureLabel] = {
    "SEX_CD": FeatureLabel("성별", "translated_field_meaning", sensitive=True),
    "AGE_ORDINAL": FeatureLabel("연령대", "translated_field_meaning", sensitive=True),
    "AGE_IS_ETC": FeatureLabel("AGE_IS_ETC", "unverified_code", sensitive=True),
    "MBR_RK": FeatureLabel("MBR_RK", "unverified_code"),
    "PURPOSE_ETC_PURPOSE": FeatureLabel("PURPOSE_ETC_PURPOSE", "unverified_code"),
    **{name: FeatureLabel(f"{label} 업종 소비액", "legacy_spending_category_map") for name, label in _SPENDING.items()},
    **{name: FeatureLabel(name.replace("_", " "), "column_name") for name in _KOREAN_COLUMNS},
    **{name: FeatureLabel(label, "translated_field_meaning") for name, label in _TRANSLATED.items()},
}


def display_name(feature_name: str) -> str:
    """Staff-facing name: unverified codes and sensitive attributes are labelled, not hidden."""
    entry = CATALOG[feature_name]
    text = entry.label
    if entry.label_source == "unverified_code":
        text += UNVERIFIED_SUFFIX
    if entry.sensitive:
        text += SENSITIVE_SUFFIX
    return text
