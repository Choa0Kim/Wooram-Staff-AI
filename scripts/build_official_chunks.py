"""Build heading-aware page-span chunk candidates for official-public PDFs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pypdf import PdfReader
from transformers import AutoTokenizer


MODEL_ID = "BAAI/bge-m3"
CHUNKER_VERSION = "official-heading-v1"
MAX_TOKENS = 600

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
RAG_DIR = REPO_ROOT / "data" / "rag"
DEFAULT_MANIFEST = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_rag-corpus-manifest.json"
DEFAULT_OUT = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_official-chunks.jsonl"


@dataclass(frozen=True)
class BoundaryRule:
    label: str
    pattern: str
    path: tuple[str, ...]


@dataclass(frozen=True)
class Boundary:
    start: int
    label: str
    path: tuple[str, ...]


@dataclass(frozen=True)
class PageSpan:
    start: int
    end: int
    page: int


def rx(text: str) -> str:
    return r"\s*".join(map(re.escape, text))


RULES: dict[str, list[BoundaryRule]] = {
    "official-001": [
        BoundaryRule("제목/핵심 요약", r"제\s*목\s*:", ("제목/핵심 요약",)),
        BoundaryRule("1 추진 배경", r"1\s*추진\s*배경", ("1 추진 배경",)),
        BoundaryRule("2 주요 추진 내용", r"2\s*주요\s*추진\s*내용", ("2 주요 추진 내용",)),
        BoundaryRule("2 > 가", r"가\.\s*", ("2 주요 추진 내용", "가")),
        BoundaryRule("2 > 나", r"나\.\s*", ("2 주요 추진 내용", "나")),
        BoundaryRule("2 > 다", r"다\.\s*", ("2 주요 추진 내용", "다")),
        BoundaryRule("3 기대 효과", r"3\s*기대\s*효과", ("3 기대 효과",)),
        BoundaryRule("4 향후 일정", r"4\s*향후\s*일정", ("4 향후 일정",)),
    ],
    "official-002": [
        BoundaryRule("I. 추진 배경", r"I\.\s*추진\s*배경", ("I. 추진 배경",)),
        BoundaryRule(
            "II. 금융회사 여신심사 선진화 방안",
            r"II\.\s*금융회사\s*여신심사\s*선진화\s*방안",
            ("II. 금융회사 여신심사 선진화 방안",),
        ),
        BoundaryRule(
            "1 新DTI 도입 방안",
            r"1\s*新DTI\s*도입\s*방안",
            ("II. 금융회사 여신심사 선진화 방안", "1 新DTI 도입 방안"),
        ),
        BoundaryRule(
            "가. 소득 산정방식",
            r"가\.\s*소득\s*산정방식",
            ("II. 금융회사 여신심사 선진화 방안", "1 新DTI 도입 방안", "가. 소득 산정방식"),
        ),
        BoundaryRule(
            "① 2년 소득 확인",
            r"①\s*1년치\s*소득|①\s*2년\s*소득|①\s*2개년",
            (
                "II. 금융회사 여신심사 선진화 방안",
                "1 新DTI 도입 방안",
                "가. 소득 산정방식",
                "① 2년 소득 확인",
            ),
        ),
        BoundaryRule(
            "② 1년 미만 소득 환산",
            r"②\s*차주가\s*1년\s*미만",
            (
                "II. 금융회사 여신심사 선진화 방안",
                "1 新DTI 도입 방안",
                "가. 소득 산정방식",
                "② 1년 미만 소득 환산",
            ),
        ),
        BoundaryRule(
            "③ 인정소득/신고소득 활용",
            r"③\s*인정소득|③\s*신고소득",
            (
                "II. 금융회사 여신심사 선진화 방안",
                "1 新DTI 도입 방안",
                "가. 소득 산정방식",
                "③ 인정소득/신고소득 활용",
            ),
        ),
        BoundaryRule(
            "나. 부채 산정방식",
            r"나\.\s*부채\s*산정방식",
            ("II. 금융회사 여신심사 선진화 방안", "1 新DTI 도입 방안", "나. 부채 산정방식"),
        ),
        BoundaryRule(
            "다. 실수요자 보호",
            r"다\.\s*실수요자\s*보호",
            ("II. 금융회사 여신심사 선진화 방안", "1 新DTI 도입 방안", "다. 실수요자 보호"),
        ),
        BoundaryRule(
            "2 DSR 도입 방안",
            r"2\s*DSR\s*도입\s*방안",
            ("II. 금융회사 여신심사 선진화 방안", "2 DSR 도입 방안"),
        ),
        BoundaryRule(
            "가. DSR 산출방식",
            r"가\.\s*DSR\s*산출방식",
            ("II. 금융회사 여신심사 선진화 방안", "2 DSR 도입 방안", "가. DSR 산출방식"),
        ),
        BoundaryRule(
            "나. 활용방안",
            r"나\.\s*활용방안",
            ("II. 금융회사 여신심사 선진화 방안", "2 DSR 도입 방안", "나. 활용방안"),
        ),
        BoundaryRule(
            "3 개인사업자대출 여신심사가이드라인",
            r"3\s*개인사업자대출\s*여신심사\s*가이드라인",
            ("II. 금융회사 여신심사 선진화 방안", "3 개인사업자대출 여신심사가이드라인"),
        ),
        BoundaryRule("III", r"III\.", ("III.",)),
        BoundaryRule("IV. 향후 추진계획", r"IV\.\s*향후\s*추진계획", ("IV. 향후 추진계획",)),
    ],
    "official-003": [
        BoundaryRule("Ⅰ. 추진 배경", r"Ⅰ\.\s*추진\s*배경", ("Ⅰ. 추진 배경",)),
        BoundaryRule("Ⅱ. 기본 방향", r"Ⅱ\.\s*기본\s*방향", ("Ⅱ. 기본 방향",)),
        BoundaryRule("Ⅲ. 세부 추진과제", r"Ⅲ\.\s*세부\s*추진과제", ("Ⅲ. 세부 추진과제",)),
        BoundaryRule(
            "【1】평가의 정확성 제고",
            r"【1】\s*평가의\s*정확성\s*제고",
            ("Ⅲ. 세부 추진과제", "【1】평가의 정확성 제고"),
        ),
        BoundaryRule(
            "1 이용 금융업권에 따른 평가상 차등 완화",
            r"1\s*이용\s*금융업권에\s*따른\s*평가상\s*차등\s*완화",
            ("Ⅲ. 세부 추진과제", "【1】평가의 정확성 제고", "1 이용 금융업권에 따른 평가상 차등 완화"),
        ),
        BoundaryRule(
            "2 신용등급제→점수제로 전환",
            r"2\s*신용등급제\s*→\s*점수제로\s*전환",
            ("Ⅲ. 세부 추진과제", "【1】평가의 정확성 제고", "2 신용등급제→점수제로 전환"),
        ),
        BoundaryRule(
            "3 비금융정보 활용방식 개선",
            r"3\s*비금융정보\s*활용방식\s*개선",
            ("Ⅲ. 세부 추진과제", "【1】평가의 정확성 제고", "3 비금융정보 활용방식 개선"),
        ),
        BoundaryRule(
            "【2】평가체계의 공정성 강화",
            r"【2】\s*평가체계의\s*공정성\s*강화",
            ("Ⅲ. 세부 추진과제", "【2】평가체계의 공정성 강화"),
        ),
        BoundaryRule(
            "1 연체정보 등록기준 강화",
            r"1\s*연체정보\s*등록기준\s*강화",
            ("Ⅲ. 세부 추진과제", "【2】평가체계의 공정성 강화", "1 연체정보 등록기준 강화"),
        ),
        BoundaryRule(
            "2 단기연체·상거래 연체 이력정보 활용 제한",
            r"2\s*단기연체.*상거래\s*연체\s*이력정보\s*활용\s*제한",
            ("Ⅲ. 세부 추진과제", "【2】평가체계의 공정성 강화", "2 단기연체·상거래 연체 이력정보 활용 제한"),
        ),
        BoundaryRule(
            "3 장기연체 정보의 과도한 활용 제한",
            r"3\s*장기연체\s*정보의\s*과도한\s*활용\s*제한",
            ("Ⅲ. 세부 추진과제", "【2】평가체계의 공정성 강화", "3 장기연체 정보의 과도한 활용 제한"),
        ),
        BoundaryRule(
            "【3】평가의 투명성·책임성 강화",
            r"【3】\s*평가의\s*투명성.*책임성\s*강화",
            ("Ⅲ. 세부 추진과제", "【3】평가의 투명성·책임성 강화"),
        ),
        BoundaryRule(
            "1 평가지표 공개 확대",
            r"1\s*평가지표\s*공개\s*확대",
            ("Ⅲ. 세부 추진과제", "【3】평가의 투명성·책임성 강화", "1 평가지표 공개 확대"),
        ),
        BoundaryRule(
            "2 본인 평가결과에 대한 상세설명 제공",
            r"2\s*본인\s*평가결과에\s*대한\s*상세설명\s*제공",
            ("Ⅲ. 세부 추진과제", "【3】평가의 투명성·책임성 강화", "2 본인 평가결과에 대한 상세설명 제공"),
        ),
        BoundaryRule(
            "3 외부 독립위원회 설치",
            r"3\s*외부\s*독립위원회\s*설치",
            ("Ⅲ. 세부 추진과제", "【3】평가의 투명성·책임성 강화", "3 외부 독립위원회 설치"),
        ),
        BoundaryRule(
            "4 CB사 자체검증 내실화",
            r"4\s*CB사\s*자체검증\s*내실화",
            ("Ⅲ. 세부 추진과제", "【3】평가의 투명성·책임성 강화", "4 CB사 자체검증 내실화"),
        ),
        BoundaryRule(
            "【4】소비자 권리보호 강화",
            r"【4】\s*소비자\s*권리보호\s*강화",
            ("Ⅲ. 세부 추진과제", "【4】소비자 권리보호 강화"),
        ),
        BoundaryRule(
            "1 중요사실 통지의무 등 강화",
            r"1\s*중요사실\s*통지의무\s*등\s*강화",
            ("Ⅲ. 세부 추진과제", "【4】소비자 권리보호 강화", "1 중요사실 통지의무 등 강화"),
        ),
        BoundaryRule(
            "2 정보주체의 적극적 대응권 보장",
            r"2\s*정보주체의\s*적극적\s*대응권\s*보장",
            ("Ⅲ. 세부 추진과제", "【4】소비자 권리보호 강화", "2 정보주체의 적극적 대응권 보장"),
        ),
        BoundaryRule(
            "Ⅳ. 기대효과 및 향후 정책 추진방향",
            r"Ⅳ\.\s*기대효과\s*및\s*향후\s*정책\s*추진방향",
            ("Ⅳ. 기대효과 및 향후 정책 추진방향",),
        ),
        BoundaryRule("Ⅴ. 추진일정", r"Ⅴ\.\s*추진일정", ("Ⅴ. 추진일정",)),
    ],
    "official-004": [
        BoundaryRule("제목/핵심 요약", r"제\s*목", ("제목/핵심 요약",)),
        BoundaryRule("1 개요", r"개\s*요\s*1\.", ("1 개요",)),
        BoundaryRule("2 여신심사 가이드라인 시행 준비상황", r"여신심사\s*가이드라인\s*시행\s*준비상황\s*2\.", ("2 여신심사 가이드라인 시행 준비상황",)),
        BoundaryRule("3 은행권에 대한 협조 요청사항", r"은행권에\s*대한\s*협조\s*요청사항\s*3\.", ("3 은행권에 대한 협조 요청사항",)),
        BoundaryRule("4 향후 추진계획", r"향후\s*추진계획\s*4\.", ("4 향후 추진계획",)),
    ],
    "official-005": [
        BoundaryRule("제목/핵심 요약", r"제\s*목\s*:", ("제목/핵심 요약",)),
        BoundaryRule("Ⅰ. 추진 배경", r"Ⅰ\.\s*추진\s*배경", ("Ⅰ. 추진 배경",)),
        BoundaryRule(
            "Ⅱ. 가계대출 여신심사 선진화 가이드라인 개정",
            r"Ⅱ\.\s*가계대출.*여신심사\s*선진화.*가이드라인.*개정",
            ("Ⅱ. 가계대출 여신심사 선진화 가이드라인 개정",),
        ),
        BoundaryRule(
            "1 총부채원리금상환비율(DSR) 도입",
            r"1\s*총부채원리금상환비율\(DSR\)\s*도입",
            ("Ⅱ. 가계대출 여신심사 선진화 가이드라인 개정", "1 총부채원리금상환비율(DSR) 도입"),
        ),
        BoundaryRule(
            "가. DSR 적용대상",
            r"가\.\s*DSR\s*적용대상",
            ("Ⅱ. 가계대출 여신심사 선진화 가이드라인 개정", "1 총부채원리금상환비율(DSR) 도입", "가. DSR 적용대상"),
        ),
        BoundaryRule(
            "나. 소득 산정방식",
            r"나\.\s*소득\s*산정방식",
            ("Ⅱ. 가계대출 여신심사 선진화 가이드라인 개정", "1 총부채원리금상환비율(DSR) 도입", "나. 소득 산정방식"),
        ),
        BoundaryRule(
            "다. 부채 산정방식",
            r"다\.\s*부채\s*산정방식",
            ("Ⅱ. 가계대출 여신심사 선진화 가이드라인 개정", "1 총부채원리금상환비율(DSR) 도입", "다. 부채 산정방식"),
        ),
        BoundaryRule(
            "라. DSR 활용방안",
            r"라\.\s*DSR\s*활용방안",
            ("Ⅱ. 가계대출 여신심사 선진화 가이드라인 개정", "1 총부채원리금상환비율(DSR) 도입", "라. DSR 활용방안"),
        ),
        BoundaryRule(
            "2 Stress DTI 도입",
            r"2\s*변동금리\s*주담대\s*금리상승\s*리스크\s*반영",
            ("Ⅱ. 가계대출 여신심사 선진화 가이드라인 개정", "2 Stress DTI 도입"),
        ),
        BoundaryRule(
            "Ⅲ. 개인사업자대출 여신심사 가이드라인 제정",
            r"Ⅲ\..*개인사업자대출\s*여신심사\s*가이드라인.*제정",
            ("Ⅲ. 개인사업자대출 여신심사 가이드라인 제정",),
        ),
        BoundaryRule(
            "1 부동산임대업 여신심사 강화",
            r"1\s*부동산임대업\s*여신심사\s*강화",
            ("Ⅲ. 개인사업자대출 여신심사 가이드라인 제정", "1 부동산임대업 여신심사 강화"),
        ),
        BoundaryRule(
            "가. RTI 도입",
            r"가\.\s*부동산임대업\s*이자상환비율\(RTI\)\s*도입",
            ("Ⅲ. 개인사업자대출 여신심사 가이드라인 제정", "1 부동산임대업 여신심사 강화", "가. RTI 도입"),
        ),
        BoundaryRule(
            "나. 일부 분할상환 제도 도입",
            r"나\.\s*일부\s*분할상환\s*제도\s*도입",
            ("Ⅲ. 개인사업자대출 여신심사 가이드라인 제정", "1 부동산임대업 여신심사 강화", "나. 일부 분할상환 제도 도입"),
        ),
        BoundaryRule(
            "2 개인사업자대출 리스크 관리",
            r"2\s*개인사업자대출\s*리스크\s*관리",
            ("Ⅲ. 개인사업자대출 여신심사 가이드라인 제정", "2 개인사업자대출 리스크 관리"),
        ),
        BoundaryRule(
            "가. 업종별 편중리스크 관리 강화",
            r"가\.\s*업종별\s*편중리스크\s*관리\s*강화",
            ("Ⅲ. 개인사업자대출 여신심사 가이드라인 제정", "2 개인사업자대출 리스크 관리", "가. 업종별 편중리스크 관리 강화"),
        ),
        BoundaryRule(
            "나. LTI 도입",
            r"나\.\s*소득대비대출비율\(LTI\)\s*도입",
            ("Ⅲ. 개인사업자대출 여신심사 가이드라인 제정", "2 개인사업자대출 리스크 관리", "나. LTI 도입"),
        ),
        BoundaryRule("Ⅳ. 기대효과", r"Ⅳ\.\s*기대효과", ("Ⅳ. 기대효과",)),
        BoundaryRule("Ⅴ. 향후 계획", r"Ⅴ\.\s*향후\s*계획", ("Ⅴ. 향후 계획",)),
        BoundaryRule("Q&A 1", r"1\.\s*가계대출\s*취급시\s*DSR", ("붙임 Q&A", "질문 1")),
        BoundaryRule("Q&A 2", r"2\.\s*DSR도입으로", ("붙임 Q&A", "질문 2")),
        BoundaryRule("Q&A 3", r"3\.\s*Stress\s*금리", ("붙임 Q&A", "질문 3")),
        BoundaryRule("Q&A 4", r"4\.\s*가이드라인을\s*개정", ("붙임 Q&A", "질문 4")),
        BoundaryRule("Q&A 5", r"5\.\s*개인사업자대출", ("붙임 Q&A", "질문 5")),
        BoundaryRule("Q&A 6", r"6\.\s*RTI\s*시행", ("붙임 Q&A", "질문 6")),
        BoundaryRule("Q&A 7", r"7\.\s*업종별\s*한도설정", ("붙임 Q&A", "질문 7")),
        BoundaryRule("Q&A 8", r"8\.\s*업종별\s*대출한도", ("붙임 Q&A", "질문 8")),
    ],
}

SKIP_PAGES: dict[str, set[int]] = {
    "official-002": {1, 2},
    "official-003": {1, 2},
    "official-005": {13},
}


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"(?m)^\s*-\s*\d+\s*-\s*$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def official_sources() -> list[dict[str, Any]]:
    sources = yaml.safe_load((RAG_DIR / "sources.yaml").read_text(encoding="utf-8"))
    return [
        source
        for source in sources["documents"]
        if source["source_type"] == "OFFICIAL_PUBLIC" and source["is_approved"]
    ]


def manifest_by_document_id(manifest_path: Path) -> dict[str, dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {entry["document_id"]: entry for entry in manifest["documents"]}


def trim_before_start(document_id: str, text: str) -> str:
    if document_id in {"official-001", "official-004", "official-005"}:
        match = re.search(r"제\s*목\s*:?", text)
        if match:
            return text[match.start() :]
    return text


def postprocess_document_text(document_id: str, text: str) -> str:
    if document_id == "official-004":
        text = re.sub(
            r"보\s*도\s*참\s*고\s*자\s*료.*?(?=여신심사\s*가이드라인\s*시행\s*준비상황\s*2\.)",
            "",
            text,
            flags=re.DOTALL,
        )
    return text


def source_text_with_pages(source: dict[str, Any]) -> tuple[str, list[PageSpan]]:
    reader = PdfReader(str(RAG_DIR / source["file"]))
    document_id = source["document_id"]
    parts: list[str] = []
    spans: list[PageSpan] = []
    cursor = 0

    for page_number, page in enumerate(reader.pages, start=1):
        if page_number in SKIP_PAGES.get(document_id, set()):
            continue
        text = clean_text(page.extract_text() or "")
        if not text:
            continue
        text = trim_before_start(document_id, text)
        if not text:
            continue
        if parts:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(text)
        cursor += len(text)
        spans.append(PageSpan(start=start, end=cursor, page=page_number))

    return postprocess_document_text(document_id, "".join(parts)), spans


def pages_for_range(spans: list[PageSpan], start: int, end: int) -> tuple[int, int]:
    pages = [span.page for span in spans if span.start < end and span.end > start]
    if not pages:
        raise SystemExit("no page span found for chunk")
    return min(pages), max(pages)


def find_boundaries(document_id: str, text: str) -> list[Boundary]:
    found: dict[int, Boundary] = {}
    for rule in RULES[document_id]:
        for match in re.finditer(rule.pattern, text):
            found.setdefault(match.start(), Boundary(match.start(), rule.label, rule.path))
    boundaries = sorted(found.values(), key=lambda boundary: boundary.start)
    if not boundaries:
        return [Boundary(0, "본문", ("본문",))]
    if boundaries[0].start > 0:
        boundaries.insert(0, Boundary(0, "도입부", ("도입부",)))
    return boundaries


def split_to_budget(text: str, breadcrumb: str, tokenizer) -> list[str]:
    if count_tokens(tokenizer, breadcrumb + text) <= MAX_TOKENS:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        low = start + 1
        high = len(text)
        best = low
        while low <= high:
            mid = (low + high) // 2
            candidate = text[start:mid].strip()
            if candidate and count_tokens(tokenizer, breadcrumb + candidate) <= MAX_TOKENS:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        candidate = text[start:best].strip()
        if not candidate:
            raise SystemExit("cannot split official section within token budget")
        chunks.append(candidate)
        start = best
    return chunks


def chunk_id(document_id: str, version: str, sequence: int, part: int) -> str:
    version_id = version.replace(".", "-")
    return f"{document_id}-v{version_id}-heading-{sequence:03d}-{part:02d}"


def build_chunk(
    *,
    source: dict[str, Any],
    manifest_entry: dict[str, Any],
    sequence: int,
    part_number: int,
    section_path: tuple[str, ...],
    page_start: int,
    page_end: int,
    display_text: str,
    tokenizer,
) -> dict[str, Any]:
    breadcrumb = " > ".join([source["title"], *section_path])
    embedding_text = f"[{breadcrumb}]\n{display_text}".strip()
    token_count = count_tokens(tokenizer, embedding_text)
    question = section_path[-1] if section_path and section_path[0] == "붙임 Q&A" else None
    return {
        "chunk_id": chunk_id(source["document_id"], source["version"], sequence, part_number),
        "document_id": source["document_id"],
        "document_title": source["title"],
        "issuer": source["issuer"],
        "source_type": source["source_type"],
        "version": source["version"],
        "effective_date": source["effective_date"],
        "section_path": list(section_path),
        "article": None,
        "question": question,
        "page_start": page_start,
        "page_end": page_end,
        "line_start": None,
        "line_end": None,
        "chunk_type": "official_heading",
        "token_count": token_count,
        "display_text": display_text,
        "embedding_text": embedding_text,
        "is_approved": bool(source["is_approved"]),
        "content_hash": manifest_entry["content_hash"],
        "display_text_hash": sha256_text(display_text),
        "embedding_model_id": MODEL_ID,
        "chunker_version": CHUNKER_VERSION,
        "page_mapping_status": "mapped",
        "redistributed_in_repository": manifest_entry["redistributed_in_repository"],
    }


def chunks_for_source(source: dict[str, Any], manifest_entry: dict[str, Any], tokenizer) -> list[dict[str, Any]]:
    text, page_spans = source_text_with_pages(source)
    boundaries = find_boundaries(source["document_id"], text)
    chunks: list[dict[str, Any]] = []

    for index, boundary in enumerate(boundaries, start=1):
        end = boundaries[index].start if index < len(boundaries) else len(text)
        section_text = text[boundary.start : end].strip()
        if not section_text:
            continue
        breadcrumb = "[" + " > ".join([source["title"], *boundary.path]) + "]\n"
        for part_number, part in enumerate(split_to_budget(section_text, breadcrumb, tokenizer), start=1):
            part_start = text.find(part, boundary.start, end)
            if part_start < 0:
                part_start = boundary.start
            part_end = part_start + len(part)
            page_start, page_end = pages_for_range(page_spans, part_start, part_end)
            chunks.append(
                build_chunk(
                    source=source,
                    manifest_entry=manifest_entry,
                    sequence=index,
                    part_number=part_number,
                    section_path=boundary.path,
                    page_start=page_start,
                    page_end=page_end,
                    display_text=part,
                    tokenizer=tokenizer,
                )
            )
    return chunks


def validate_chunks(chunks: list[dict[str, Any]]) -> None:
    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate chunk_id found")
    oversized = [chunk["chunk_id"] for chunk in chunks if chunk["token_count"] > MAX_TOKENS]
    if oversized:
        raise SystemExit(f"chunks exceed {MAX_TOKENS} tokens: {oversized}")
    if any(chunk["source_type"] != "OFFICIAL_PUBLIC" for chunk in chunks):
        raise SystemExit("non-official chunk found")
    if any(chunk["page_start"] is None or chunk["page_end"] is None for chunk in chunks):
        raise SystemExit("official chunk without page mapping found")
    if any(chunk["chunker_version"] != CHUNKER_VERSION for chunk in chunks):
        raise SystemExit("wrong official chunker version found")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    manifest_entries = manifest_by_document_id(args.manifest)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    chunks: list[dict[str, Any]] = []
    for source in official_sources():
        chunks.extend(chunks_for_source(source, manifest_entries[source["document_id"]], tokenizer))
    chunks.sort(key=lambda chunk: chunk["chunk_id"])
    validate_chunks(chunks)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False, sort_keys=False) + "\n")

    print(f"wrote {args.out}")
    print(f"chunks={len(chunks)} max_tokens={max(chunk['token_count'] for chunk in chunks)}")
    by_document: dict[str, int] = {}
    for chunk in chunks:
        by_document[chunk["document_id"]] = by_document.get(chunk["document_id"], 0) + 1
    for document_id, count in sorted(by_document.items()):
        print(f"{document_id}={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
