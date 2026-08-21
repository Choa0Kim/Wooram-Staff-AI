"""Analyze official-public PDF text shape before writing chunking rules."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from pypdf import PdfReader
from transformers import AutoTokenizer


MODEL_ID = "BAAI/bge-m3"

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
RAG_DIR = REPO_ROOT / "data" / "rag"
DEFAULT_OUT = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_official-pdf-structure.md"

HEADING_PATTERNS = [
    ("numbered_section", re.compile(r"^\s*\d+\.\s*\S+")),
    ("korean_numbered", re.compile(r"^\s*[가-힣]\.\s*\S+")),
    ("roman", re.compile(r"^\s*[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+\.\s*\S+")),
    ("bullet_dash", re.compile(r"^\s*[-ㆍ]\s*\S+")),
    ("attachment", re.compile(r"붙임|참고|별첨|첨부|참조")),
    ("table_like", re.compile(r"구분|내용|현행|개선|대상|비고")),
]


def load_sources() -> list[dict[str, Any]]:
    sources = yaml.safe_load((RAG_DIR / "sources.yaml").read_text(encoding="utf-8"))
    return [
        source
        for source in sources["documents"]
        if source["source_type"] == "OFFICIAL_PUBLIC" and source["is_approved"]
    ]


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def page_lines(text: str) -> list[str]:
    return [normalize_line(line) for line in text.splitlines() if normalize_line(line)]


def candidate_headings(lines: list[str]) -> list[str]:
    candidates: list[str] = []
    for line in lines:
        if len(line) > 80:
            continue
        if any(pattern.search(line) for _, pattern in HEADING_PATTERNS[:-1]):
            candidates.append(line)
    return candidates[:8]


def pattern_counts(lines: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for line in lines:
        for name, pattern in HEADING_PATTERNS:
            if pattern.search(line):
                counts[name] += 1
    return counts


def analyze_document(source: dict[str, Any], tokenizer) -> dict[str, Any]:
    path = RAG_DIR / source["file"]
    reader = PdfReader(str(path))
    pages: list[dict[str, Any]] = []
    all_lines: list[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        lines = page_lines(text)
        all_lines.extend(lines)
        pages.append(
            {
                "page": page_number,
                "chars": len(text),
                "tokens": count_tokens(tokenizer, text) if text.strip() else 0,
                "lines": len(lines),
                "headings": candidate_headings(lines),
            }
        )

    total_text = "\n".join(all_lines)
    counts = pattern_counts(all_lines)
    return {
        "document_id": source["document_id"],
        "title": source["title"],
        "version": source["version"],
        "effective_date": source["effective_date"],
        "pages": len(reader.pages),
        "total_chars": sum(page["chars"] for page in pages),
        "total_tokens": count_tokens(tokenizer, total_text) if total_text.strip() else 0,
        "pattern_counts": dict(counts),
        "page_stats": pages,
    }


def recommended_unit(doc: dict[str, Any]) -> str:
    counts = Counter(doc["pattern_counts"])
    if doc["pages"] <= 2:
        return "문서 전체 또는 제목/본문 2단위"
    if counts["roman"] >= 2 or counts["numbered_section"] >= 4:
        return "장/절/번호 목록 단위"
    if counts["attachment"] >= 2:
        return "본문과 붙임/참고 단위 분리"
    return "페이지-문단 묶음 단위"


def render_report(docs: list[dict[str, Any]]) -> str:
    lines = [
        "# Official PDF Structure Analysis",
        "",
        "공식 공개 PDF를 청킹하기 전에 pypdf 추출 텍스트의 구조를 점검한 결과다.",
        "토큰 수는 `BAAI/bge-m3` 토크나이저 기준이며, 원본 PDF는 재배포하지 않는다.",
        "",
        "## Summary",
        "",
        "| 문서 | 페이지 | 추출 토큰 | 주요 패턴 | 권장 자연 단위 |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for doc in docs:
        counts = Counter(doc["pattern_counts"])
        pattern_summary = ", ".join(
            f"{name}:{count}" for name, count in counts.most_common(4) if count
        ) or "none"
        lines.append(
            "| {document_id} | {pages} | {tokens} | {patterns} | {unit} |".format(
                document_id=doc["document_id"],
                pages=doc["pages"],
                tokens=doc["total_tokens"],
                patterns=pattern_summary,
                unit=recommended_unit(doc),
            )
        )

    lines.extend(
        [
            "",
            "## Page Samples",
            "",
        ]
    )
    for doc in docs:
        lines.extend(
            [
                f"### {doc['document_id']}",
                "",
                f"- title: {doc['title']}",
                f"- version: {doc['version']}",
                f"- effective_date: {doc['effective_date']}",
                "",
                "| page | chars | tokens | lines | heading candidates |",
                "| ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for page in doc["page_stats"][:5]:
            headings = "<br>".join(page["headings"][:3]) if page["headings"] else ""
            lines.append(
                f"| {page['page']} | {page['chars']} | {page['tokens']} | {page['lines']} | {headings} |"
            )
        if len(doc["page_stats"]) > 5:
            last = doc["page_stats"][-1]
            headings = "<br>".join(last["headings"][:3]) if last["headings"] else ""
            lines.append(
                f"| {last['page']} | {last['chars']} | {last['tokens']} | {last['lines']} | {headings} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Chunking Implication",
            "",
            "- 공식문서는 합성 가이드처럼 조 단위가 안정적으로 반복되지 않는다.",
            "- 1쪽짜리 보도참고 문서는 문서 전체 또는 제목/본문 2단위로 충분하다.",
            "- 10쪽 이상 문서는 장/절/번호 목록과 붙임/참고 경계를 우선 자연 단위로 삼는다.",
            "- 표가 섞인 페이지는 표 제목과 행 맥락을 보존해야 하며, 복잡한 표는 MVP에서 요약 청크로 다루지 않는다.",
            "- 페이지 번호는 PDF에서 확인 가능하므로 공식문서 chunk에는 `page_start`와 `page_end`를 채운다.",
            "- 목표 크기는 합성 가이드와 동일하게 강제 병합하지 않고, `600` 토큰 초과 시에만 문장 경계 split을 적용한다.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    docs = [analyze_document(source, tokenizer) for source in load_sources()]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_report(docs), encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")
    for doc in docs:
        print(
            "{document_id}: pages={pages} tokens={tokens} unit={unit}".format(
                document_id=doc["document_id"],
                pages=doc["pages"],
                tokens=doc["total_tokens"],
                unit=recommended_unit(doc),
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
