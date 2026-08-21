"""Evaluate retrieval against the official-document golden question set."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from evaluate_synthetic_retrieval import BM25Index, SearchHit, dense_search, rrf
from index_synthetic_chunks import MODEL_ID, QDRANT_URL


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_CHUNKS = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_all-rag-chunks.jsonl"
DEFAULT_GOLDEN = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_official-golden-questions.tsv"
DEFAULT_OUT = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_official-topk-inspection.tsv"
DEFAULT_COLLECTION = "wooram_evidence_bge_m3_v1"
TITLE_SUMMARY_SECTION = "제목/핵심 요약"
DOMAIN_PHRASES = (
    "新DTI",
    "DSR",
    "RTI",
    "LTI",
    "Stress DTI",
    "소득 산정방식",
    "부채 산정방식",
    "DSR 적용대상",
    "DSR 산출",
    "개인사업자대출",
    "관리대상업종",
    "비금융정보",
    "연체정보",
    "신용등급제",
    "점수제",
    "상세설명",
    "향후 추진계획",
)


def section_text(payload: dict[str, Any]) -> str:
    return " ".join(str(part) for part in payload.get("section_path") or [])


def metadata_adjustment(query: str, hit: SearchHit) -> float:
    payload = hit.payload
    section = section_text(payload)
    text = " ".join(
        [
            str(payload.get("document_title") or ""),
            section,
            str(payload.get("article") or ""),
            str(payload.get("question") or ""),
        ]
    )

    matched_phrases = [
        phrase
        for phrase in DOMAIN_PHRASES
        if phrase.lower() in query.lower() and phrase.lower() in text.lower()
    ]
    adjustment = min(len(matched_phrases), 3) * 0.0003
    if section == TITLE_SUMMARY_SECTION and not any(term in query for term in ("핵심", "목적", "요약")):
        adjustment -= 0.0005
    return adjustment


def metadata_rerank(query: str, hits: list[SearchHit], limit: int) -> list[SearchHit]:
    candidates: list[SearchHit] = []
    for hit in hits:
        candidates.append(
            SearchHit(
                chunk_id=hit.chunk_id,
                score=hit.score + metadata_adjustment(query, hit),
                rank=hit.rank,
                payload=hit.payload,
            )
        )

    candidates.sort(key=lambda hit: hit.score, reverse=True)
    selected: list[SearchHit] = []
    seen_sections: set[tuple[str, str]] = set()
    overflow: list[SearchHit] = []
    for hit in candidates:
        payload = hit.payload
        key = (str(payload.get("document_id") or ""), section_text(payload))
        if key in seen_sections:
            overflow.append(hit)
            continue
        seen_sections.add(key)
        selected.append(hit)
        if len(selected) == limit:
            break

    if len(selected) < limit:
        selected.extend(overflow[: limit - len(selected)])

    return [
        SearchHit(chunk_id=hit.chunk_id, score=hit.score, rank=rank, payload=hit.payload)
        for rank, hit in enumerate(selected[:limit], start=1)
    ]


def load_chunks(path: Path) -> list[dict[str, Any]]:
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not chunks:
        raise SystemExit(f"no chunks found: {path}")
    return chunks


def load_questions(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise SystemExit(f"no official golden questions found: {path}")
    return rows


def int_or_none(value: Any) -> int | None:
    if value in {None, ""}:
        return None
    return int(value)


def page_overlap(question: dict[str, str], hit: SearchHit) -> bool:
    expected_start = int_or_none(question.get("expected_page_start"))
    expected_end = int_or_none(question.get("expected_page_end"))
    actual_start = int_or_none(hit.payload.get("page_start"))
    actual_end = int_or_none(hit.payload.get("page_end"))
    if None in {expected_start, expected_end, actual_start, actual_end}:
        return False
    return actual_start <= expected_end and expected_start <= actual_end


def doc_hit(question: dict[str, str], hit: SearchHit) -> bool:
    return hit.payload.get("document_id") == question.get("expected_document_id")


def section_hit(question: dict[str, str], hit: SearchHit) -> bool:
    expected = " ".join((question.get("expected_section") or "").split())
    actual = " ".join(str(part) for part in hit.payload.get("section_path") or [])
    actual = " ".join(actual.split())
    if not expected or not actual:
        return False
    return expected in actual or actual in expected


def evidence_hit(question: dict[str, str], hit: SearchHit) -> bool:
    if question.get("expected_answerability") != "answerable":
        return False
    return doc_hit(question, hit) and page_overlap(question, hit)


def build_rows(args: argparse.Namespace) -> list[dict[str, str]]:
    chunks = load_chunks(args.chunks)
    questions = load_questions(args.golden)
    bm25 = BM25Index(chunks)
    model = SentenceTransformer(MODEL_ID)
    client = QdrantClient(url=args.qdrant_url, check_compatibility=True)

    rows: list[dict[str, str]] = []
    for question in questions:
        dense_hits = dense_search(
            client=client,
            model=model,
            collection=args.collection,
            query=question["query"],
            limit=args.top_k,
        )
        bm25_hits = bm25.search(question["query"], limit=args.top_k)
        hybrid_hits = rrf(
            dense_hits,
            bm25_hits,
            limit=args.top_k,
            rrf_k=args.rrf_k,
            dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
        )
        rerank_hits = metadata_rerank(question["query"], hybrid_hits, args.top_k)

        for method, hits in (
            ("dense", dense_hits),
            ("bm25", bm25_hits),
            ("hybrid", hybrid_hits),
            ("hybrid_rerank", rerank_hits),
        ):
            for hit in hits:
                payload = hit.payload
                rows.append(
                    {
                        "question_id": question["question_id"],
                        "category": question["category"],
                        "query": question["query"],
                        "expected_answerability": question["expected_answerability"],
                        "expected_document_id": question["expected_document_id"],
                        "expected_section": question["expected_section"],
                        "expected_page_start": question["expected_page_start"],
                        "expected_page_end": question["expected_page_end"],
                        "method": method,
                        "rank": str(hit.rank),
                        "chunk_id": hit.chunk_id,
                        "document_id": str(payload.get("document_id") or ""),
                        "page_start": str(payload.get("page_start") or ""),
                        "page_end": str(payload.get("page_end") or ""),
                        "section": " > ".join(payload.get("section_path") or []),
                        "chunk_type": str(payload.get("chunk_type") or ""),
                        "score": f"{hit.score:.6f}",
                        "doc_hit": str(doc_hit(question, hit)).lower(),
                        "page_overlap": str(page_overlap(question, hit)).lower(),
                        "section_hit": str(section_hit(question, hit)).lower(),
                        "evidence_hit": str(evidence_hit(question, hit)).lower(),
                    }
                )
    return rows


def print_summary(rows: list[dict[str, str]]) -> None:
    answerable_ids = {
        row["question_id"] for row in rows if row["expected_answerability"] == "answerable"
    }
    for method in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        top1 = top3 = top5 = 0
        for question_id in sorted(answerable_ids):
            hits = [
                row
                for row in rows
                if row["question_id"] == question_id and row["method"] == method
            ]
            hits.sort(key=lambda row: int(row["rank"]))
            top1 += bool(hits[:1] and hits[0]["evidence_hit"] == "true")
            top3 += any(row["evidence_hit"] == "true" for row in hits[:3])
            top5 += any(row["evidence_hit"] == "true" for row in hits[:5])
        total = len(answerable_ids)
        print(f"{method}: top1={top1}/{total} top3={top3}/{total} top5={top5}/{total}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.25)
    args = parser.parse_args()

    rows = build_rows(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {args.out}")
    print_summary(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
