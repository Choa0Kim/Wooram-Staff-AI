"""Verify the generated corpus manifest against the files actually on disk.

This recomputes every hash and page count independently of
build_corpus_manifest.py, and checks that the synthetic guides really contain the
articles, tables and stamps they are supposed to, so a silently truncated render
cannot pass as a complete document.

Exits non-zero on any mismatch.

Run from the repository root:

    .\\ai\\.venv\\Scripts\\python.exe scripts\\verify_corpus.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = REPO_ROOT / "data" / "rag"
WORKSPACE = REPO_ROOT.parent / "_workspace" / "wooram-staff-ai"
MANIFEST = WORKSPACE / "06_rag-corpus-manifest.json"
DOCUMENT_SCHEMA = WORKSPACE / "04_document-schema.json"
EXTRACTION_EVAL = WORKSPACE / "05_extraction-eval.tsv"

# A synthetic guide restates the system's contract in prose. If the two drift
# apart, retrieval answers the employee with rules the software does not apply.
# These markers let the guide be checked against the schema instead of trusted.
MARKER = re.compile(r"<!--\s*contract:(?P<key>[a-z_]+)(?:\s*=\s*(?P<value>[^>]*?))?\s*-->")

# rag-chunking-spec.md leaves comparison semantics to the schema, so the guide
# must state a tolerance that means the same thing as the schema's mode.
TOLERANCE_FOR_COMPARISON = {
    "numeric_exact_match": "없음",
    "exact_normalized_match": "정규화 후 완전 일치",
    "normalized_text_match": "정규화 후 완전 일치",
}

STAMP = "합성 예시 문서"

# Markers chosen to span the whole of each guide: first article, a mid-document
# exception clause, the table, and the last FAQ entry. If the renderer drops a
# tail section, the last markers disappear.
SYNTHETIC_MARKERS = {
    "synthetic-001": [
        "제1조 (목적)",
        "제7조",
        "제11조 (예외 승인)",
        "강화 검토",
        "증빙소득",
        "질문 7",
        "부칙",
    ],
    "synthetic-002": [
        "제1조 (목적)",
        "제5조 (필수 항목)",
        "제10조",
        "제14조",
        "희망 대출금",
        "질문 8",
        "부칙",
    ],
}


def find_marker(lines: list[str], key: str) -> tuple[int, str | None] | None:
    """Return the line index after a contract marker, and its inline value."""
    for index, line in enumerate(lines):
        match = MARKER.search(line)
        if match and match.group("key") == key:
            value = match.group("value")
            return index + 1, value.strip() if value else None
    return None


def read_numbered_items(lines: list[str], start: int) -> list[str]:
    items = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped:
            if items:
                break
            continue
        match = re.match(r"^\d+\.\s+(.*)$", stripped)
        if not match:
            break
        items.append(match.group(1).strip())
    return items


def read_table(lines: list[str], start: int) -> list[list[str]]:
    rows = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped:
            if rows:
                break
            continue
        if not stripped.startswith("|"):
            break
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if all(set(c) <= set("-: ") and c for c in cells):
            continue
        rows.append(cells)
    return rows


def check_guide_matches_contract() -> list[str]:
    """Check the synthetic guide against 04_document-schema.json and the eval set.

    This exists because a guide was once authored from memory and listed fields
    the system never extracts. Structural checks passed it; only comparing it
    against the schema catches that class of error.
    """
    failures: list[str] = []

    if not DOCUMENT_SCHEMA.exists():
        return [f"document schema not found: {DOCUMENT_SCHEMA}"]

    schema = json.loads(DOCUMENT_SCHEMA.read_text(encoding="utf-8"))
    required = schema["required_fields"]
    expected_names = {field["display_name"] for field in required}
    comparison_by_name = {
        field["display_name"]: field["comparison"] for field in required
    }

    guide = RAG_DIR / "synthetic" / "document-verification-guide-v1.md"
    if not guide.exists():
        return [f"synthetic guide not found: {guide}"]
    lines = guide.read_text(encoding="utf-8").splitlines()

    # 1. the guide's required-field list must be exactly the schema's fields
    located = find_marker(lines, "required_fields")
    if located is None:
        failures.append(
            "document-verification-guide: missing <!-- contract:required_fields -->"
        )
    else:
        listed = set(read_numbered_items(lines, located[0]))
        if not listed:
            failures.append("document-verification-guide: required-field list is empty")
        missing = sorted(expected_names - listed)
        invented = sorted(listed - expected_names)
        if missing:
            failures.append(
                f"document-verification-guide: schema requires {missing} but the "
                "guide does not list them"
            )
        if invented:
            failures.append(
                f"document-verification-guide: guide lists {invented}, which the "
                "system never extracts (04_document-schema.json)"
            )
        print(f"required fields: guide lists {sorted(listed)}")
        print(f"                 schema requires {sorted(expected_names)}")

    # 2. each tolerance must mean the same thing as the schema's comparison mode
    located = find_marker(lines, "field_comparison_table")
    if located is None:
        failures.append(
            "document-verification-guide: missing "
            "<!-- contract:field_comparison_table -->"
        )
    else:
        rows = read_table(lines, located[0])
        if not rows:
            failures.append("document-verification-guide: comparison table is empty")
        else:
            header, *body = rows
            try:
                name_col = header.index("항목")
                tolerance_col = header.index("허용 오차")
            except ValueError:
                failures.append(
                    "document-verification-guide: comparison table needs 항목 and "
                    f"허용 오차 columns, found {header}"
                )
                body = []
            for row in body:
                name = row[name_col]
                tolerance = row[tolerance_col]
                comparison = comparison_by_name.get(name)
                if comparison is None:
                    failures.append(
                        f"document-verification-guide: comparison table row '{name}' "
                        "is not a schema field"
                    )
                    continue
                expected = TOLERANCE_FOR_COMPARISON[comparison]
                if tolerance != expected:
                    failures.append(
                        f"document-verification-guide: '{name}' says tolerance "
                        f"'{tolerance}' but the schema's {comparison} means "
                        f"'{expected}'"
                    )

    # 3. the low-confidence threshold must classify the recorded demo cases the
    #    same way 05_extraction-eval.tsv does
    located = find_marker(lines, "low_confidence_threshold")
    if located is None or located[1] is None:
        failures.append(
            "document-verification-guide: missing "
            "<!-- contract:low_confidence_threshold=... -->"
        )
    elif not EXTRACTION_EVAL.exists():
        failures.append(f"extraction eval not found: {EXTRACTION_EVAL}")
    else:
        threshold = float(located[1])
        with EXTRACTION_EVAL.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        conflicts = []
        for row in rows:
            confidence = float(row["confidence"])
            status = row["status"]
            below = confidence < threshold
            if below and status not in {"missing", "low_confidence"}:
                conflicts.append(
                    f"{row['case_id']}/{row['field_name']} confidence "
                    f"{confidence} < {threshold} but status is '{status}'"
                )
            if not below and status == "missing":
                conflicts.append(
                    f"{row['case_id']}/{row['field_name']} confidence "
                    f"{confidence} >= {threshold} but status is 'missing'"
                )
        if conflicts:
            failures.append(
                "document-verification-guide: threshold "
                f"{threshold} contradicts 05_extraction-eval.tsv: {conflicts}"
            )
        print(
            f"low-confidence threshold {threshold}: consistent with "
            f"{len(rows)} recorded demo rows"
            if not conflicts
            else f"low-confidence threshold {threshold}: {len(conflicts)} conflicts"
        )

    # 4. the review guide cites the verification guide by article number. If one
    #    guide is renumbered, that citation silently points at the wrong rule.
    review_guide = RAG_DIR / "synthetic" / "customer-review-guide-v1.md"
    if review_guide.exists():
        located = find_marker(lines, "required_fields")
        article = None
        if located is not None:
            for line in reversed(lines[: located[0]]):
                heading = re.match(r"^###\s+(제\d+조)", line.strip())
                if heading:
                    article = heading.group(1)
                    break
        if article is None:
            failures.append(
                "document-verification-guide: could not determine which article "
                "holds the required-field list"
            )
        else:
            citation = f"「고객 제출서류 검증 가이드」 {article}"
            if citation not in review_guide.read_text(encoding="utf-8"):
                failures.append(
                    f"customer-review-guide: cross-reference should cite {citation}, "
                    "which is where the required-field list actually lives"
                )
            else:
                print(f"cross-reference: review guide correctly cites {citation}")

    return failures


def main() -> int:
    if not MANIFEST.exists():
        print(f"ERROR manifest not found: {MANIFEST}", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_id = {doc["document_id"]: doc for doc in manifest["documents"]}
    failures: list[str] = []

    print("=== hash and page count, recomputed from disk ===")
    for pdf in sorted(RAG_DIR.rglob("*.pdf")):
        doc = by_id.get(pdf.stem)
        if doc is None:
            failures.append(f"{pdf.stem}: on disk but absent from the manifest")
            continue
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        pages = len(PdfReader(str(pdf)).pages)
        hash_ok = f"sha256:{digest}" == doc["content_hash"]
        page_ok = pages == doc["page_count"]
        if not hash_ok:
            failures.append(f"{pdf.stem}: content_hash mismatch")
        if not page_ok:
            failures.append(
                f"{pdf.stem}: page_count says {doc['page_count']}, file has {pages}"
            )
        print(
            "{:15s} hash={:9s} pages={:3d} {}".format(
                pdf.stem,
                "OK" if hash_ok else "MISMATCH",
                pages,
                "OK" if page_ok else "MISMATCH",
            )
        )

    missing_files = [
        doc_id for doc_id, doc in by_id.items()
        if not (RAG_DIR / ("synthetic" if doc["source_type"] == "SYNTHETIC_INTERNAL" else "official") / f"{doc_id}.pdf").exists()
    ]
    for doc_id in missing_files:
        failures.append(f"{doc_id}: in the manifest but not on disk")

    print("\n=== synthetic guide completeness and stamping ===")
    for doc_id, markers in SYNTHETIC_MARKERS.items():
        path = RAG_DIR / "synthetic" / f"{doc_id}.pdf"
        if not path.exists():
            failures.append(f"{doc_id}: synthetic PDF missing")
            continue
        reader = PdfReader(str(path))
        page_texts = [page.extract_text() or "" for page in reader.pages]
        full_text = "\n".join(page_texts)
        absent = [marker for marker in markers if marker not in full_text]
        stamped = sum(1 for text in page_texts if STAMP in text)
        print(
            f"{doc_id}: {len(page_texts)} pages, {len(full_text):,} chars, "
            f"stamp on {stamped}/{len(page_texts)} pages"
        )
        if absent:
            failures.append(f"{doc_id}: missing content markers {absent}")
            print(f"  MISSING: {absent}")
        else:
            print("  all content markers present")
        if stamped != len(page_texts):
            failures.append(
                f"{doc_id}: synthetic stamp missing on "
                f"{len(page_texts) - stamped} page(s)"
            )

    print("\n=== synthetic guide agrees with the system contract ===")
    failures.extend(check_guide_matches_contract())

    print("\n=== separation and totals ===")
    leaked = [
        doc["document_id"]
        for doc in manifest["documents"]
        if doc["source_type"] == "OFFICIAL_PUBLIC" and doc["redistributed_in_repository"]
    ]
    if leaked:
        failures.append(f"official documents marked as redistributed: {leaked}")
    print(f"official documents marked for redistribution: {len(leaked)} (expected 0)")

    totals = manifest["totals"]
    print(
        "documents={document_count} pages={page_count} "
        "official={official_public} synthetic={synthetic_internal} "
        "approved={approved}".format(**totals)
    )
    in_range = 60 <= totals["page_count"] <= 100
    print(f"page target 60-100: {'IN RANGE' if in_range else 'OUT OF RANGE'}")
    if not in_range:
        print(
            "  NOTE not a hard failure; rag-chunking-spec.md requires the real "
            "count to be recorded, not padded."
        )

    if failures:
        print()
        for failure in failures:
            print(f"ERROR {failure}", file=sys.stderr)
        return 1

    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
