"""Print extracted text from a corpus PDF, for reading source documents.

Read-only helper. Used to study the terminology and structure of the official
documents before authoring the synthetic guides, so their wording follows real
convention instead of guesswork.

    .\\ai\\.venv\\Scripts\\python.exe scripts\\dump_pdf_text.py official-002 1 6
"""

from __future__ import annotations

import sys
from pathlib import Path

from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = REPO_ROOT / "data" / "rag"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    doc_id = sys.argv[1]
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    last = int(sys.argv[3]) if len(sys.argv) > 3 else first

    matches = list(RAG_DIR.rglob(f"{doc_id}.pdf"))
    if not matches:
        print(f"not found: {doc_id}.pdf", file=sys.stderr)
        return 1

    reader = PdfReader(str(matches[0]))
    for number in range(first, min(last, len(reader.pages)) + 1):
        print(f"----- page {number} -----")
        print(reader.pages[number - 1].extract_text() or "(no extractable text)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
