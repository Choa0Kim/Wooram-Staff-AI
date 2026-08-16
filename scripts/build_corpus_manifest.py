"""Render the synthetic corpus guides to PDF and generate the RAG corpus manifest.

The manifest is generated, never hand-written: page counts and content hashes are
read from the actual files so they cannot be claimed without evidence.

Run from the repository root:

    .\\ai\\.venv\\Scripts\\python.exe scripts\\build_corpus_manifest.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml
from pypdf import PdfReader
from reportlab import rl_config

# Suppress the PDF creation/modification timestamps before anything builds a
# canvas. Without this every run produces a different byte stream, so the
# manifest hash would change even when the content did not.
rl_config.invariant = 1

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.cidfonts import UnicodeCIDFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = REPO_ROOT / "data" / "rag"
DEFAULT_OUT = REPO_ROOT.parent / "_workspace" / "wooram-staff-ai" / "06_rag-corpus-manifest.json"

# Adobe CID fonts ship with reportlab and are referenced, not embedded, so no
# font file is redistributed.
SERIF = "HYSMyeongJo-Medium"
SANS = "HYGothic-Medium"

STAMP = "합성 예시 문서 — 실제 사내 규정 아님"


def register_fonts() -> None:
    for name in (SERIF, SANS):
        pdfmetrics.registerFont(UnicodeCIDFont(name))


def styles() -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle(
            "title", fontName=SANS, fontSize=20, leading=28, spaceAfter=10
        ),
        "notice": ParagraphStyle(
            "notice",
            fontName=SANS,
            fontSize=10,
            leading=15,
            textColor=colors.HexColor("#b02a37"),
            borderPadding=6,
            spaceAfter=12,
        ),
        "chapter": ParagraphStyle(
            "chapter", fontName=SANS, fontSize=15, leading=22, spaceBefore=18, spaceAfter=8
        ),
        "article": ParagraphStyle(
            "article", fontName=SANS, fontSize=12, leading=18, spaceBefore=12, spaceAfter=5
        ),
        "body": ParagraphStyle(
            "body", fontName=SERIF, fontSize=10.5, leading=17, spaceAfter=6
        ),
        "item": ParagraphStyle(
            "item", fontName=SERIF, fontSize=10.5, leading=17, leftIndent=12, spaceAfter=4
        ),
        "cell": ParagraphStyle("cell", fontName=SERIF, fontSize=9, leading=13),
        "cellhead": ParagraphStyle(
            "cellhead", fontName=SANS, fontSize=9, leading=13, alignment=TA_CENTER
        ),
    }


def escape(text: str) -> str:
    """Escape XML and convert the small subset of inline markdown we author."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def build_table(rows: list[list[str]], st: dict[str, ParagraphStyle]) -> Table:
    header, *body = rows
    data = [[Paragraph(escape(c), st["cellhead"]) for c in header]]
    data += [[Paragraph(escape(c), st["cell"]) for c in row] for row in body]
    table = Table(data, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa0a6")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef0f4")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def markdown_to_flowables(markdown: str, st: dict[str, ParagraphStyle]) -> list:
    """Render the authored subset of markdown: headings, quotes, lists, tables."""
    flow: list = []
    lines = markdown.splitlines()
    index = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            flow.append(Paragraph(escape(" ".join(paragraph)), st["body"]))
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            index += 1
            continue

        # Contract markers (<!-- contract:... -->) tie sections of the guide to
        # the machine-readable schema so verify_corpus.py can check them. They
        # are authoring metadata and must not reach the rendered page.
        if stripped.startswith("<!--"):
            flush_paragraph()
            while index < len(lines) and "-->" not in lines[index]:
                index += 1
            index += 1
            continue

        if stripped.startswith("|"):
            flush_paragraph()
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = split_table_row(lines[index])
                if not all(set(c) <= set("-: ") and c for c in cells):
                    rows.append(cells)
                index += 1
            if rows:
                flow.append(Spacer(1, 4))
                flow.append(build_table(rows, st))
                flow.append(Spacer(1, 8))
            continue

        if stripped.startswith("### "):
            flush_paragraph()
            flow.append(Paragraph(escape(stripped[4:]), st["article"]))
        elif stripped.startswith("## "):
            flush_paragraph()
            flow.append(Paragraph(escape(stripped[3:]), st["chapter"]))
        elif stripped.startswith("# "):
            flush_paragraph()
            flow.append(Paragraph(escape(stripped[2:]), st["title"]))
        elif stripped.startswith("> "):
            flush_paragraph()
            flow.append(
                KeepTogether(Paragraph("■ " + escape(stripped[2:]), st["notice"]))
            )
        elif stripped.startswith("- "):
            flush_paragraph()
            flow.append(Paragraph("• " + escape(stripped[2:]), st["item"]))
        else:
            paragraph.append(stripped)

        index += 1

    flush_paragraph()
    return flow


def stamp_page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont(SANS, 8)
    canvas.setFillColor(colors.HexColor("#b02a37"))
    canvas.drawString(20 * mm, 12 * mm, STAMP)
    canvas.setFillColor(colors.HexColor("#5f6368"))
    canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, str(canvas.getPageNumber()))
    canvas.restoreState()


def render_pdf(markdown_path: Path, pdf_path: Path, title: str) -> None:
    st = styles()
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        title=title,
        author="DEMO",
        subject=STAMP,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        invariant=1,
    )
    flow = markdown_to_flowables(markdown_path.read_text(encoding="utf-8"), st)
    if not flow:
        raise SystemExit(f"{markdown_path} produced no content")
    doc.build(flow, onFirstPage=stamp_page, onLaterPages=stamp_page)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_hash(source: dict) -> str | None:
    """Return the declared sha256, rejecting anything that is not 64 hex chars.

    A digest of only decimal digits is valid sha256 but YAML parses it as an
    integer, which would make a truthiness check skip verification silently.
    Anything malformed is an error, never a reason to stop verifying.
    """
    raw = source.get("sha256")
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise SystemExit(
            f"{source['document_id']}: sha256 in sources.yaml is not 64 hex "
            f"characters: {raw!r}. Quote the value so YAML keeps it a string."
        )
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    register_fonts()
    sources = yaml.safe_load((RAG_DIR / "sources.yaml").read_text(encoding="utf-8"))

    entries = []
    problems = []

    for source in sources["documents"]:
        pdf_path = RAG_DIR / source["file"]

        if source.get("markdown"):
            render_pdf(RAG_DIR / source["markdown"], pdf_path, source["title"])

        if not pdf_path.exists():
            problems.append(
                f"{source['document_id']}: {source['file']} missing. "
                "Run scripts/fetch_corpus.py first."
            )
            continue

        digest = sha256_of(pdf_path)
        expected = expected_hash(source)
        if expected is not None and expected != digest:
            problems.append(
                f"{source['document_id']}: sha256 mismatch. "
                f"expected {expected}, got {digest}"
            )
            continue

        entries.append(
            {
                "document_id": source["document_id"],
                "title": source["title"],
                "issuer": source["issuer"],
                "source_type": source["source_type"],
                "version": source["version"],
                "effective_date": source["effective_date"],
                "source_url": source.get("source_url"),
                "landing_url": source.get("landing_url"),
                "license": source.get("license"),
                "retrieved_at": source.get("retrieved_at"),
                "page_count": len(PdfReader(str(pdf_path)).pages),
                "is_approved": bool(source["is_approved"]),
                "content_hash": f"sha256:{digest}",
                "redistributed_in_repository": source["source_type"] != "OFFICIAL_PUBLIC",
            }
        )

    if problems:
        for problem in problems:
            print(f"ERROR {problem}", file=sys.stderr)
        return 1

    entries.sort(key=lambda entry: entry["document_id"])
    approved = [entry for entry in entries if entry["is_approved"]]

    manifest = {
        "spec": "docs/harness/wooram-staff-ai/rag-chunking-spec.md",
        "generated_by": "scripts/build_corpus_manifest.py",
        "totals": {
            "document_count": len(entries),
            "page_count": sum(entry["page_count"] for entry in entries),
            "official_public": sum(
                1 for entry in entries if entry["source_type"] == "OFFICIAL_PUBLIC"
            ),
            "synthetic_internal": sum(
                1 for entry in entries if entry["source_type"] == "SYNTHETIC_INTERNAL"
            ),
            "approved": len(approved),
            "approved_page_count": sum(entry["page_count"] for entry in approved),
        },
        "documents": entries,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    totals = manifest["totals"]
    print(f"wrote {args.out}")
    print(
        "documents={document_count} official={official_public} "
        "synthetic={synthetic_internal} approved={approved} "
        "pages={page_count}".format(**totals)
    )
    if not 60 <= totals["page_count"] <= 100:
        print(
            f"NOTE page_count {totals['page_count']} is outside the 60-100 target "
            "in rag-chunking-spec.md section 2.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
