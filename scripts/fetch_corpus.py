"""Download the third-party corpus documents and verify them against sources.yaml.

The PDFs under data/rag/official/ are gitignored: their licence does not clearly
permit redistributing the files, so this repository stores only their URL and
sha256. This script rebuilds that part of the corpus from the original
publishers.

A hash mismatch is a hard failure, not a warning. If a publisher replaces a file
at the same URL, indexing it silently would mean the manifest describes content
the corpus no longer contains.

Run from the repository root:

    .\\ai\\.venv\\Scripts\\python.exe scripts\\fetch_corpus.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = REPO_ROOT / "data" / "rag"
PDF_MAGIC = b"%PDF-"
USER_AGENT = "wooram-staff-ai-corpus-fetch/1.0"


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


def download(url: str, target: Path, timeout: int) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force", action="store_true", help="re-download files that already verify"
    )
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    sources = yaml.safe_load((RAG_DIR / "sources.yaml").read_text(encoding="utf-8"))
    failures = []

    for source in sources["documents"]:
        document_id = source["document_id"]
        url = source.get("source_url")
        expected = expected_hash(source)

        if not url:
            print(f"skip     {document_id}  authored in this repository")
            continue

        target = RAG_DIR / source["file"]

        if target.exists() and not args.force:
            if expected is not None and sha256_of(target) == expected:
                print(f"ok       {document_id}  already present and verified")
                continue

        try:
            download(url, target, args.timeout)
        except Exception as error:  # noqa: BLE001 - report any transport failure
            failures.append(f"{document_id}: download failed: {error}")
            continue

        head = target.read_bytes()[: len(PDF_MAGIC)]
        if head != PDF_MAGIC:
            failures.append(
                f"{document_id}: {url} did not return a PDF "
                f"(leading bytes {head!r}). The publisher may now serve an "
                "error page or require a session."
            )
            continue

        digest = sha256_of(target)
        if expected is not None and digest != expected:
            failures.append(
                f"{document_id}: sha256 mismatch.\n"
                f"  expected {expected}\n"
                f"  actual   {digest}\n"
                "  The published file changed. Review it, then update sources.yaml "
                "deliberately rather than trusting the new content."
            )
            continue

        state = "verified" if expected else f"sha256={digest}"
        print(f"fetched  {document_id}  {len(target.read_bytes()):,} bytes  {state}")

    if failures:
        print()
        for failure in failures:
            print(f"ERROR {failure}", file=sys.stderr)
        return 1

    print("\nall corpus documents present and verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
