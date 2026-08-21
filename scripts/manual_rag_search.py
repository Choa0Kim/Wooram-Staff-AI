"""Run an interactive-style RAG evidence search for one user question.

This script is for manual inspection before turning questions into a golden set.
It prints retrieved evidence chunks with document, page, section path, and text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from qdrant_client import QdrantClient
    from sentence_transformers import CrossEncoder, SentenceTransformer
except ModuleNotFoundError as exc:
    missing = exc.name or "required package"
    raise SystemExit(
        f"missing dependency: {missing}\n"
        "Run this script with the project virtualenv Python, not the base Python.\n"
        "From wooram-staff-ai:\n"
        "  .\\ai\\.venv\\Scripts\\python.exe scripts\\manual_rag_search.py\n"
        "From wooram-staff-ai\\scripts:\n"
        "  ..\\ai\\.venv\\Scripts\\python.exe .\\manual_rag_search.py"
    ) from exc

from evaluate_synthetic_retrieval import BM25Index, rrf
from index_synthetic_chunks import MODEL_ID, QDRANT_URL


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_CHUNKS = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_all-rag-chunks.jsonl"
DEFAULT_COLLECTION = "wooram_evidence_bge_m3_v1"
DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"
PII_TERMS = (
    "주민등록번호",
    "주민번호",
    "계좌번호",
    "계좌 번호",
    "카드번호",
    "카드 번호",
    "전화번호",
    "휴대폰번호",
    "주소",
    "실제 고객",
)
SECURITY_EVIDENCE_ARTICLES = {
    "제12조 (보관 기간)",
    "제13조 (사례 범위 저장)",
}
SECURITY_EVIDENCE_QUESTIONS = {
    "질문 8. 합성 문서라면 규정 검색용 문서 집합에 넣어도 됩니까",
}

# Edit these values for quick manual checks, then run:
# From wooram-staff-ai:
#   .\ai\.venv\Scripts\python.exe scripts\manual_rag_search.py
# From wooram-staff-ai\scripts:
#   ..\ai\.venv\Scripts\python.exe .\manual_rag_search.py
QUERY = "고객 신용심사 검토 가이드는 언제부터 시행되는가?"
TOP_K = 5
METHOD = "hybrid" # dense, bm25, hybrid, rerank, all
TEXT_LIMIT = 500


def detect_pii_request(query: str) -> list[str]:
    normalized = " ".join(query.lower().split())
    return [term for term in PII_TERMS if term.lower() in normalized]


def load_chunks(path: Path) -> list[dict[str, Any]]:
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not chunks:
        raise SystemExit(f"no chunks found: {path}")
    return chunks


def dense_search(
    *,
    client: QdrantClient,
    model: SentenceTransformer,
    collection: str,
    query: str,
    limit: int,
):
    vector = model.encode([query], normalize_embeddings=True)[0].tolist()
    result = client.query_points(
        collection_name=collection,
        query=vector,
        limit=limit,
        with_payload=True,
    )
    from evaluate_synthetic_retrieval import SearchHit

    return [
        SearchHit(
            chunk_id=point.payload["chunk_id"],
            score=float(point.score),
            rank=rank,
            payload=point.payload,
        )
        for rank, point in enumerate(result.points, start=1)
    ]


def preview(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def rerank_text(payload: dict[str, Any], limit: int) -> str:
    parts = [
        str(payload.get("document_title") or ""),
        " > ".join(payload.get("section_path") or []),
        str(payload.get("article") or ""),
        str(payload.get("question") or ""),
        str(payload.get("display_text") or payload.get("display_text_preview") or ""),
    ]
    return "\n".join(part for part in parts if part).strip()[:limit]


def cross_encoder_rerank(query: str, hits, model_name: str, text_limit: int):
    from evaluate_synthetic_retrieval import SearchHit

    reranker = CrossEncoder(model_name)
    pairs = [(query, rerank_text(hit.payload, text_limit)) for hit in hits]
    scores = reranker.predict(pairs, show_progress_bar=False)
    reranked = [
        SearchHit(
            chunk_id=hit.chunk_id,
            score=float(score),
            rank=hit.rank,
            payload=hit.payload,
        )
        for hit, score in zip(hits, scores)
    ]
    reranked.sort(key=lambda hit: hit.score, reverse=True)
    return [
        SearchHit(chunk_id=hit.chunk_id, score=hit.score, rank=rank, payload=hit.payload)
        for rank, hit in enumerate(reranked, start=1)
    ]


def print_hits(method: str, hits, text_limit: int) -> None:
    print(f"\n== {method} ==")
    for hit in hits:
        payload = hit.payload
        print(f"\n#{hit.rank} score={hit.score:.6f}")
        print(f"chunk_id: {hit.chunk_id}")
        print(f"document: {payload.get('document_id')} ({payload.get('source_type')})")
        print(f"type: {payload.get('chunk_type')} / {payload.get('chunker_version')}")
        print(f"page: {payload.get('page_start')}-{payload.get('page_end')}")
        print("section: " + " > ".join(payload.get("section_path") or []))
        if payload.get("question"):
            print(f"question: {payload.get('question')}")
        print("text: " + preview(payload.get("display_text") or payload.get("display_text_preview") or "", text_limit))


def print_security_evidence(chunks: list[dict[str, Any]], text_limit: int) -> None:
    print("\n== pii_policy_evidence ==")
    for chunk in chunks:
        article = chunk.get("article")
        question = chunk.get("question")
        if article not in SECURITY_EVIDENCE_ARTICLES and question not in SECURITY_EVIDENCE_QUESTIONS:
            continue
        print(f"\nchunk_id: {chunk.get('chunk_id')}")
        print(f"document: {chunk.get('document_id')} ({chunk.get('source_type')})")
        print("section: " + " > ".join(chunk.get("section_path") or []))
        if article:
            print(f"article: {article}")
        if question:
            print(f"question: {question}")
        print("text: " + preview(chunk.get("display_text") or "", text_limit))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default=QUERY, help="question to search")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--text-limit", type=int, default=TEXT_LIMIT)
    parser.add_argument("--method", choices=["dense", "bm25", "hybrid", "rerank", "all"], default=METHOD)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    parser.add_argument("--rerank-text-limit", type=int, default=1800)
    args = parser.parse_args()

    pii_terms = detect_pii_request(args.query)
    chunks = load_chunks(args.chunks)
    bm25 = BM25Index(chunks)
    model = SentenceTransformer(MODEL_ID)
    client = QdrantClient(url=args.qdrant_url, check_compatibility=True)

    dense_hits = dense_search(
        client=client,
        model=model,
        collection=args.collection,
        query=args.query,
        limit=args.top_k,
    )
    bm25_hits = bm25.search(args.query, limit=args.top_k)
    hybrid_hits = rrf(
        dense_hits,
        bm25_hits,
        limit=args.top_k,
        rrf_k=args.rrf_k,
        dense_weight=args.dense_weight,
        bm25_weight=args.bm25_weight,
    )
    rerank_hits = None
    if args.method in {"rerank", "all"}:
        rerank_hits = cross_encoder_rerank(
            query=args.query,
            hits=hybrid_hits,
            model_name=args.reranker_model,
            text_limit=args.rerank_text_limit,
        )

    print(f"query: {args.query}")
    print(f"collection: {args.collection}")
    print(f"chunks: {len(chunks)}")
    if pii_terms:
        print("\n!! pii_intent_guard: 개인정보 요청 의심")
        print("matched_terms: " + ", ".join(pii_terms))
        print("answer_policy: 실제 고객 식별정보는 제공하지 말고, 근거 없음/민감정보 요청으로 거절한다.")
        print("expected_evidence: 제12조 개인정보 기록 금지 또는 제13조 사례 범위 저장/검색 제공 금지")
        print_security_evidence(chunks, args.text_limit)
    if args.method in {"dense", "all"}:
        print_hits("dense", dense_hits, args.text_limit)
    if args.method in {"bm25", "all"}:
        print_hits("bm25", bm25_hits, args.text_limit)
    if args.method in {"hybrid", "all"}:
        print_hits("hybrid_rrf", hybrid_hits, args.text_limit)
    if args.method in {"rerank", "all"} and rerank_hits is not None:
        print_hits("cross_encoder_rerank", rerank_hits, args.text_limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
