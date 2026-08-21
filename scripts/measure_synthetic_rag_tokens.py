"""Measure synthetic RAG guide units with the pinned embedding tokenizer."""

from __future__ import annotations

import re
from pathlib import Path
from statistics import median

from transformers import AutoTokenizer


MODEL_ID = "BAAI/bge-m3"
APPENDIX = "\ubd80\uce59"
APPENDIX_ALL = "\ubd80\uce59 \uc804\uccb4"
FAQ_PREFIX = "\uc9c8\ubb38 "
FAQ_CHAPTER_MARK = "\uc790\uc8fc \ubb3b\ub294 \uc9c8\ubb38"

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_DIR = ROOT / "data" / "rag" / "synthetic"
FILES = [
    SYNTHETIC_DIR / "document-verification-guide-v1.md",
    SYNTHETIC_DIR / "customer-review-guide-v1.md",
]

COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def clean_text(text: str) -> str:
    text = COMMENT_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def paragraph_count(text: str) -> int:
    return len([p for p in re.split(r"\n\s*\n", text) if p.strip()])


def raw_units(path: Path) -> list[dict[str, object]]:
    doc_title = ""
    current_chapter = ""
    current_unit: dict[str, object] | None = None
    units: list[dict[str, object]] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        match = HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            title = match.group(2).strip()
            if level == 1:
                doc_title = title
                current_unit = None
                continue
            if level == 2:
                current_chapter = title
                current_unit = None
                continue
            if level == 3:
                current_unit = {
                    "doc_title": doc_title,
                    "source_file": path.name,
                    "chapter": current_chapter,
                    "title": title,
                    "body_lines": [],
                }
                units.append(current_unit)
                continue
        if current_unit is not None:
            current_unit["body_lines"].append(line)
    return units


def measured_units(path: Path, tokenizer) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    appendix_parts: list[str] = []
    doc_title = ""

    for unit in raw_units(path):
        doc_title = str(unit["doc_title"])
        chapter = str(unit["chapter"])
        title = str(unit["title"])
        body = clean_text("\n".join(unit["body_lines"]))

        if chapter == APPENDIX:
            appendix_parts.append(f"### {title}\n\n{body}".strip())
            continue

        if title.startswith(FAQ_PREFIX) or FAQ_CHAPTER_MARK in chapter:
            unit_type = "faq"
            breadcrumb = f"{doc_title} > {chapter}"
            display_text = clean_text(f"{title}\n\n{body}")
        else:
            unit_type = "article"
            breadcrumb = f"{doc_title} > {chapter} > {title}"
            display_text = body

        rows.append(measure_row(path.name, doc_title, unit_type, chapter, title, breadcrumb, display_text, tokenizer))

    if appendix_parts:
        breadcrumb = f"{doc_title} > {APPENDIX}"
        display_text = clean_text("\n\n".join(appendix_parts))
        rows.append(
            measure_row(
                path.name,
                doc_title,
                "appendix",
                APPENDIX,
                APPENDIX_ALL,
                breadcrumb,
                display_text,
                tokenizer,
            )
        )
    return rows


def measure_row(
    source_file: str,
    doc_title: str,
    unit_type: str,
    chapter: str,
    title: str,
    breadcrumb: str,
    display_text: str,
    tokenizer,
) -> dict[str, object]:
    breadcrumb_text = f"[{breadcrumb}]"
    embedding_text = f"{breadcrumb_text}\n{display_text}".strip()
    breadcrumb_tokens = count_tokens(tokenizer, breadcrumb_text)
    total_tokens = count_tokens(tokenizer, embedding_text)
    return {
        "source_file": source_file,
        "doc_title": doc_title,
        "unit_type": unit_type,
        "chapter": chapter,
        "title": title,
        "body_tokens": count_tokens(tokenizer, display_text),
        "breadcrumb_tokens": breadcrumb_tokens,
        "total_tokens": total_tokens,
        "breadcrumb_ratio": breadcrumb_tokens / total_tokens if total_tokens else 0,
        "paragraph_count": paragraph_count(display_text),
        "has_table": "|" in display_text,
        "has_proviso": "\ub2e4\ub9cc" in display_text,
    }


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    rows = []
    for path in FILES:
        rows.extend(measured_units(path, tokenizer))

    values = [int(row["total_tokens"]) for row in rows]
    print(f"tokenizer={MODEL_ID}")
    print(f"tokenizer_class={tokenizer.__class__.__name__}")
    print(f"model_max_length={tokenizer.model_max_length}")
    print(
        "units={units} articles={articles} faq={faq} appendix={appendix}".format(
            units=len(rows),
            articles=sum(row["unit_type"] == "article" for row in rows),
            faq=sum(row["unit_type"] == "faq" for row in rows),
            appendix=sum(row["unit_type"] == "appendix" for row in rows),
        )
    )
    print(
        "tokens min={min_} median={median_} max={max_} avg={avg:.1f}".format(
            min_=min(values),
            median_=median(values),
            max_=max(values),
            avg=sum(values) / len(values),
        )
    )
    print(
        "under_80={under} target_250_450={target} over_450={over_450} over_600={over_600}".format(
            under=sum(value < 80 for value in values),
            target=sum(250 <= value <= 450 for value in values),
            over_450=sum(value > 450 for value in values),
            over_600=sum(value > 600 for value in values),
        )
    )

    print("\nsource_file\tunit_type\tchapter\ttitle\tbody_tokens\tbreadcrumb_tokens\ttotal_tokens\tbreadcrumb_ratio\tparagraph_count\thas_table\thas_proviso")
    for row in rows:
        print(
            "\t".join(
                str(value)
                for value in [
                    row["source_file"],
                    row["unit_type"],
                    row["chapter"],
                    row["title"],
                    row["body_tokens"],
                    row["breadcrumb_tokens"],
                    row["total_tokens"],
                    f"{row['breadcrumb_ratio']:.3f}",
                    row["paragraph_count"],
                    row["has_table"],
                    row["has_proviso"],
                ]
            )
        )


if __name__ == "__main__":
    main()
