"""Build structure-aware chunk candidates for the synthetic RAG guides.

This script creates chunk-contract JSONL for synthetic Markdown guides only.
It does not embed text and does not write to Qdrant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from transformers import AutoTokenizer


MODEL_ID = "BAAI/bge-m3"
CHUNKER_VERSION = "synthetic-structure-v1"
MAX_TOKENS = 600

APPENDIX = "\ubd80\uce59"
APPENDIX_ALL = "\ubd80\uce59 \uc804\uccb4"
FAQ_PREFIX = "\uc9c8\ubb38 "
FAQ_CHAPTER_MARK = "\uc790\uc8fc \ubb3b\ub294 \uc9c8\ubb38"

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
RAG_DIR = REPO_ROOT / "data" / "rag"
DEFAULT_MANIFEST = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_rag-corpus-manifest.json"
DEFAULT_OUT = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_synthetic-chunks.jsonl"

COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ARTICLE_NO_RE = re.compile(r"\uc81c(\d+)\uc870")
QUESTION_NO_RE = re.compile(r"\uc9c8\ubb38\s+(\d+)")


def clean_text(text: str) -> str:
    text = COMMENT_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def synthetic_sources() -> list[dict[str, Any]]:
    sources = yaml.safe_load((RAG_DIR / "sources.yaml").read_text(encoding="utf-8"))
    return [
        source
        for source in sources["documents"]
        if source["source_type"] == "SYNTHETIC_INTERNAL" and source["is_approved"]
    ]


def manifest_by_document_id(manifest_path: Path) -> dict[str, dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {entry["document_id"]: entry for entry in manifest["documents"]}


def raw_units(path: Path) -> list[dict[str, Any]]:
    doc_title = ""
    current_chapter = ""
    current_unit: dict[str, Any] | None = None
    units: list[dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()

    for index, line in enumerate(lines, start=1):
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
                if current_unit is not None:
                    current_unit["line_end"] = index - 1
                current_unit = {
                    "doc_title": doc_title,
                    "chapter": current_chapter,
                    "title": title,
                    "line_start": index,
                    "line_end": len(lines),
                    "body_lines": [],
                }
                units.append(current_unit)
                continue
        if current_unit is not None:
            current_unit["body_lines"].append(line)
            current_unit["line_end"] = index
    return units


def article_number(title: str) -> int | None:
    match = ARTICLE_NO_RE.search(title)
    return int(match.group(1)) if match else None


def question_number(title: str) -> int | None:
    match = QUESTION_NO_RE.search(title)
    return int(match.group(1)) if match else None


def chunk_id(document_id: str, version: str, chunk_type: str, sequence: int) -> str:
    version_id = version.replace(".", "-")
    return f"{document_id}-v{version_id}-{chunk_type}-{sequence:03d}"


def build_chunk(
    *,
    source: dict[str, Any],
    manifest_entry: dict[str, Any],
    markdown_path: Path,
    chunk_type: str,
    sequence: int,
    section_path: list[str],
    article: str | None,
    question: str | None,
    display_text: str,
    line_start: int,
    line_end: int,
    tokenizer,
) -> dict[str, Any]:
    breadcrumb = " > ".join([source["title"], *section_path])
    embedding_text = f"[{breadcrumb}]\n{display_text}".strip()
    token_count = count_tokens(tokenizer, embedding_text)
    return {
        "chunk_id": chunk_id(source["document_id"], source["version"], chunk_type, sequence),
        "document_id": source["document_id"],
        "document_title": source["title"],
        "issuer": source["issuer"],
        "source_type": source["source_type"],
        "version": source["version"],
        "effective_date": source["effective_date"],
        "section_path": section_path,
        "article": article,
        "question": question,
        "page_start": None,
        "page_end": None,
        "line_start": line_start,
        "line_end": line_end,
        "chunk_type": chunk_type,
        "token_count": token_count,
        "display_text": display_text,
        "embedding_text": embedding_text,
        "is_approved": bool(source["is_approved"]),
        "content_hash": manifest_entry["content_hash"],
        "display_text_hash": sha256_text(display_text),
        "embedding_model_id": MODEL_ID,
        "chunker_version": CHUNKER_VERSION,
        "page_mapping_status": "pending",
        "redistributed_in_repository": manifest_entry["redistributed_in_repository"],
    }


def chunks_for_source(source: dict[str, Any], manifest_entry: dict[str, Any], tokenizer) -> list[dict[str, Any]]:
    markdown_path = RAG_DIR / source["markdown"]
    chunks: list[dict[str, Any]] = []
    appendix_parts: list[str] = []
    appendix_line_start: int | None = None
    appendix_line_end: int | None = None

    article_sequence = 0
    faq_sequence = 0

    for unit in raw_units(markdown_path):
        chapter = unit["chapter"]
        title = unit["title"]
        body = clean_text("\n".join(unit["body_lines"]))

        if chapter == APPENDIX:
            appendix_line_start = unit["line_start"] if appendix_line_start is None else appendix_line_start
            appendix_line_end = unit["line_end"]
            appendix_parts.append(f"### {title}\n\n{body}".strip())
            continue

        if title.startswith(FAQ_PREFIX) or FAQ_CHAPTER_MARK in chapter:
            faq_sequence += 1
            display_text = clean_text(f"{title}\n\n{body}")
            chunks.append(
                build_chunk(
                    source=source,
                    manifest_entry=manifest_entry,
                    markdown_path=markdown_path,
                    chunk_type="faq",
                    sequence=faq_sequence,
                    section_path=[chapter],
                    article=None,
                    question=title,
                    display_text=display_text,
                    line_start=unit["line_start"],
                    line_end=unit["line_end"],
                    tokenizer=tokenizer,
                )
            )
            continue

        article_sequence += 1
        article_no = article_number(title)
        chunks.append(
            build_chunk(
                source=source,
                manifest_entry=manifest_entry,
                markdown_path=markdown_path,
                chunk_type="article",
                sequence=article_no or article_sequence,
                section_path=[chapter, title],
                article=title,
                question=None,
                display_text=body,
                line_start=unit["line_start"],
                line_end=unit["line_end"],
                tokenizer=tokenizer,
            )
        )

    if appendix_parts and appendix_line_start is not None and appendix_line_end is not None:
        chunks.append(
            build_chunk(
                source=source,
                manifest_entry=manifest_entry,
                markdown_path=markdown_path,
                chunk_type="appendix",
                sequence=1,
                section_path=[APPENDIX],
                article=APPENDIX_ALL,
                question=None,
                display_text=clean_text("\n\n".join(appendix_parts)),
                line_start=appendix_line_start,
                line_end=appendix_line_end,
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
    if any(not chunk["display_text"] for chunk in chunks):
        raise SystemExit("empty display_text found")
    if any(not chunk["embedding_text"] for chunk in chunks):
        raise SystemExit("empty embedding_text found")
    if any(chunk["source_type"] != "SYNTHETIC_INTERNAL" for chunk in chunks):
        raise SystemExit("non-synthetic chunk found")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    manifest_entries = manifest_by_document_id(args.manifest)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    chunks: list[dict[str, Any]] = []
    for source in synthetic_sources():
        chunks.extend(chunks_for_source(source, manifest_entries[source["document_id"]], tokenizer))

    chunks.sort(key=lambda chunk: chunk["chunk_id"])
    validate_chunks(chunks)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False, sort_keys=False) + "\n")

    print(f"wrote {args.out}")
    print(
        "chunks={chunks} articles={articles} faq={faq} appendix={appendix} max_tokens={max_tokens}".format(
            chunks=len(chunks),
            articles=sum(chunk["chunk_type"] == "article" for chunk in chunks),
            faq=sum(chunk["chunk_type"] == "faq" for chunk in chunks),
            appendix=sum(chunk["chunk_type"] == "appendix" for chunk in chunks),
            max_tokens=max(chunk["token_count"] for chunk in chunks),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
