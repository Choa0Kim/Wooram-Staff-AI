"""Evaluate cross-encoder reranking on official-document retrieval candidates."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from evaluate_official_retrieval import (
    DEFAULT_COLLECTION,
    DEFAULT_GOLDEN,
    evidence_hit,
    load_chunks,
    load_questions,
    page_overlap,
    section_text,
)
from evaluate_synthetic_retrieval import BM25Index, SearchHit, dense_search, rrf
from index_synthetic_chunks import MODEL_ID, QDRANT_URL


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_CHUNKS = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_all-rag-chunks.jsonl"
DEFAULT_OUT = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_official-cross-encoder-rerank.tsv"
DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"


def candidate_text(payload: dict[str, Any], limit: int) -> str:
    parts = [
        str(payload.get("document_title") or ""),
        section_text(payload),
        str(payload.get("article") or ""),
        str(payload.get("question") or ""),
        str(payload.get("display_text") or payload.get("display_text_preview") or ""),
    ]
    text = "\n".join(part for part in parts if part).strip()
    return text[:limit]


def cross_encoder_rerank(
    *,
    reranker: CrossEncoder,
    query: str,
    candidates: list[SearchHit],
    limit: int,
    text_limit: int,
) -> list[SearchHit]:
    pairs = [(query, candidate_text(hit.payload, text_limit)) for hit in candidates]
    scores = reranker.predict(pairs, show_progress_bar=False)
    reranked = [
        SearchHit(
            chunk_id=hit.chunk_id,
            score=float(score),
            rank=hit.rank,
            payload=hit.payload,
        )
        for hit, score in zip(candidates, scores)
    ]
    reranked.sort(key=lambda hit: hit.score, reverse=True)
    return [
        SearchHit(chunk_id=hit.chunk_id, score=hit.score, rank=rank, payload=hit.payload)
        for rank, hit in enumerate(reranked[:limit], start=1)
    ]


def row_for_hit(question: dict[str, str], method: str, hit: SearchHit) -> dict[str, str]:
    payload = hit.payload
    return {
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
        "section": section_text(payload),
        "chunk_type": str(payload.get("chunk_type") or ""),
        "score": f"{hit.score:.6f}",
        "page_overlap": str(page_overlap(question, hit)).lower(),
        "evidence_hit": str(evidence_hit(question, hit)).lower(),
    }


def evaluate(args: argparse.Namespace) -> list[dict[str, str]]:
    chunks = load_chunks(args.chunks)
    questions = load_questions(args.golden)
    bm25 = BM25Index(chunks)
    embedder = SentenceTransformer(MODEL_ID)
    reranker = CrossEncoder(args.reranker_model)
    client = QdrantClient(url=args.qdrant_url, check_compatibility=True)

    rows: list[dict[str, str]] = []
    for question in questions:
        dense_hits = dense_search(
            client=client,
            model=embedder,
            collection=args.collection,
            query=question["query"],
            limit=args.candidate_k,
        )
        bm25_hits = bm25.search(question["query"], limit=args.candidate_k)
        hybrid_hits = rrf(
            dense_hits,
            bm25_hits,
            limit=args.candidate_k,
            rrf_k=args.rrf_k,
            dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
        )
        rerank_hits = cross_encoder_rerank(
            reranker=reranker,
            query=question["query"],
            candidates=hybrid_hits,
            limit=args.top_k,
            text_limit=args.text_limit,
        )

        for method, hits in (
            ("hybrid", hybrid_hits[: args.top_k]),
            ("cross_encoder_rerank", rerank_hits),
        ):
            for hit in hits:
                rows.append(row_for_hit(question, method, hit))
    return rows


def print_summary(rows: list[dict[str, str]]) -> None:
    answerable_ids = {
        row["question_id"] for row in rows if row["expected_answerability"] == "answerable"
    }
    for method in ("hybrid", "cross_encoder_rerank"):
        top1 = top3 = top5 = 0
        failures: list[str] = []
        for question_id in sorted(answerable_ids):
            hits = [
                row
                for row in rows
                if row["question_id"] == question_id and row["method"] == method
            ]
            hits.sort(key=lambda row: int(row["rank"]))
            hit1 = bool(hits[:1] and hits[0]["evidence_hit"] == "true")
            top1 += hit1
            top3 += any(row["evidence_hit"] == "true" for row in hits[:3])
            top5 += any(row["evidence_hit"] == "true" for row in hits[:5])
            if not hit1:
                failures.append(question_id)
        total = len(answerable_ids)
        print(
            f"{method}: top1={top1}/{total} top3={top3}/{total} "
            f"top5={top5}/{total} top1_failures={','.join(failures)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    parser.add_argument("--candidate-k", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--text-limit", type=int, default=1800)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    args = parser.parse_args()

    rows = evaluate(args)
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
