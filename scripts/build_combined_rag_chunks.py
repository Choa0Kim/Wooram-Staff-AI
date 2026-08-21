"""Combine synthetic and official chunk JSONL files for unified RAG indexing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_SYNTHETIC = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_synthetic-chunks.jsonl"
DEFAULT_OFFICIAL = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_official-chunks.jsonl"
DEFAULT_OUT = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_all-rag-chunks.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"no chunks found: {path}")
    return rows


def validate(chunks: list[dict[str, Any]]) -> None:
    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate chunk_id found")
    oversized = [chunk["chunk_id"] for chunk in chunks if chunk["token_count"] > 600]
    if oversized:
        raise SystemExit(f"chunks exceed 600 tokens: {oversized}")
    if any(not chunk.get("is_approved") for chunk in chunks):
        raise SystemExit("unapproved chunk found")
    official_without_pages = [
        chunk["chunk_id"]
        for chunk in chunks
        if chunk["source_type"] == "OFFICIAL_PUBLIC"
        and (chunk.get("page_start") is None or chunk.get("page_end") is None)
    ]
    if official_without_pages:
        raise SystemExit(f"official chunks without page mapping: {official_without_pages}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", type=Path, default=DEFAULT_SYNTHETIC)
    parser.add_argument("--official", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    chunks = [*load_jsonl(args.synthetic), *load_jsonl(args.official)]
    chunks.sort(key=lambda chunk: (chunk["source_type"], chunk["document_id"], chunk["chunk_id"]))
    validate(chunks)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False, sort_keys=False) + "\n")

    official = sum(chunk["source_type"] == "OFFICIAL_PUBLIC" for chunk in chunks)
    synthetic = sum(chunk["source_type"] == "SYNTHETIC_INTERNAL" for chunk in chunks)
    print(f"wrote {args.out}")
    print(f"chunks={len(chunks)} official={official} synthetic={synthetic}")
    print(f"max_tokens={max(chunk['token_count'] for chunk in chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
