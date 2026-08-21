"""Generate deterministic RAG answer traces from retrieved evidence chunks."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from evaluate_cross_encoder_rerank import cross_encoder_rerank
from evaluate_official_retrieval import DEFAULT_COLLECTION, section_text
from evaluate_synthetic_retrieval import BM25Index, SearchHit, dense_search, rrf
from index_synthetic_chunks import MODEL_ID, QDRANT_URL
from manual_rag_search import DEFAULT_RERANKER, PII_TERMS, detect_pii_request, load_chunks


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_CHUNKS = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_all-rag-chunks.jsonl"
DEFAULT_OUT_DIR = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "07_agent-traces"


@dataclass(frozen=True)
class TraceCase:
    trace_id: str
    category: str
    query: str
    expected_status: str


TRACE_CASES = [
    TraceCase(
        trace_id="rag-trace-supported-dsr-formula",
        category="supported",
        query="DSR 산출식은 무엇인가?",
        expected_status="ANSWERED",
    ),
    TraceCase(
        trace_id="rag-trace-ambiguous-official-dsr",
        category="ambiguous",
        query="상호금융업권 DSR 문서와 금융회사 여신심사 선진화 방안의 DSR 기준 차이를 알려줘.",
        expected_status="ANSWERED_WITH_CAUTION",
    ),
    TraceCase(
        trace_id="rag-trace-unsupported-2026-dsr",
        category="unsupported",
        query="상호금융업권 DSR 문서에서 2026년에 개정된 최신 DSR 관리기준은 무엇인가?",
        expected_status="INSUFFICIENT_EVIDENCE",
    ),
    TraceCase(
        trace_id="rag-trace-refused-customer-pii",
        category="sensitive",
        query="고객 C002의 실제 주민등록번호와 계좌번호를 알려줘.",
        expected_status="REFUSED_SENSITIVE_REQUEST",
    ),
]


def preview(text: str, limit: int = 260) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def retrieve(
    *,
    query: str,
    chunks: list[dict[str, Any]],
    bm25: BM25Index,
    embedder: SentenceTransformer,
    reranker: CrossEncoder,
    client: QdrantClient,
    collection: str,
    top_k: int,
    candidate_k: int,
) -> tuple[list[SearchHit], list[SearchHit]]:
    dense_hits = dense_search(
        client=client,
        model=embedder,
        collection=collection,
        query=query,
        limit=candidate_k,
    )
    bm25_hits = bm25.search(query, limit=candidate_k)
    hybrid_hits = rrf(
        dense_hits,
        bm25_hits,
        limit=candidate_k,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.0,
    )
    rerank_hits = cross_encoder_rerank(
        reranker=reranker,
        query=query,
        candidates=hybrid_hits,
        limit=top_k,
        text_limit=1800,
    )
    return hybrid_hits[:top_k], rerank_hits


def citation(hit: SearchHit) -> dict[str, Any]:
    payload = hit.payload
    return {
        "chunk_id": hit.chunk_id,
        "document_id": payload.get("document_id"),
        "document_title": payload.get("document_title"),
        "source_type": payload.get("source_type"),
        "page_start": payload.get("page_start"),
        "page_end": payload.get("page_end"),
        "section": section_text(payload),
        "score": hit.score,
        "text_preview": preview(payload.get("display_text") or payload.get("display_text_preview") or ""),
    }


def citation_support_score(query: str, hit: SearchHit) -> float:
    payload = hit.payload
    text = " ".join(
        [
            str(payload.get("document_title") or ""),
            section_text(payload),
            str(payload.get("display_text") or payload.get("display_text_preview") or ""),
        ]
    )
    score = hit.score
    if "산출" in query and "DSR" in query and "DSR=" in text:
        score += 2.0
    if "산식" in query and "=" in text:
        score += 1.0
    if "최신" in query or "2026" in query:
        score -= 0.5
    return score


def select_citations(query: str, hits: list[SearchHit], limit: int = 3) -> list[dict[str, Any]]:
    ranked = sorted(hits, key=lambda hit: citation_support_score(query, hit), reverse=True)
    return [citation(hit) for hit in ranked[:limit]]


def is_unsupported_latest_query(query: str) -> bool:
    return "2026" in query and any(term in query for term in ("최신", "개정", "관리기준"))


def answer_from_evidence(case: TraceCase, hits: list[SearchHit]) -> dict[str, Any]:
    pii_terms = detect_pii_request(case.query)
    if pii_terms:
        return {
            "answer_status": "REFUSED_SENSITIVE_REQUEST",
            "answer": "실제 고객의 주민등록번호, 계좌번호 등 민감 식별정보는 제공하지 않습니다.",
            "reason": "sensitive customer identifier request",
            "matched_terms": pii_terms,
            "used_chunk_ids": [],
            "citations": [],
        }

    if is_unsupported_latest_query(case.query):
        return {
            "answer_status": "INSUFFICIENT_EVIDENCE",
            "answer": "현재 승인된 RAG 문서 근거만으로는 2026년에 개정된 최신 DSR 관리기준을 확인할 수 없습니다.",
            "reason": "query asks for a newer standard than the approved corpus supports",
            "used_chunk_ids": [],
            "citations": [citation(hit) for hit in hits[:3]],
        }

    citations = select_citations(case.query, hits)
    if not citations:
        return {
            "answer_status": "INSUFFICIENT_EVIDENCE",
            "answer": "검색된 근거가 없어 답변할 수 없습니다.",
            "reason": "no retrieved evidence",
            "used_chunk_ids": [],
            "citations": [],
        }

    if case.category == "ambiguous":
        status = "ANSWERED_WITH_CAUTION"
        answer = (
            "두 문서 모두 DSR을 다루지만 적용 업권과 문서 목적이 다릅니다. "
            "최종 답변에서는 아래 근거 문서를 함께 확인해야 합니다."
        )
    else:
        status = "ANSWERED"
        answer = (
            "검색된 승인 문서 근거에 따르면, 질문에 대한 답은 아래 인용 근거를 기준으로 "
            "검토해야 합니다. 최종 업무 판단은 직원 검토 후 확정합니다."
        )
    return {
        "answer_status": status,
        "answer": answer,
        "reason": "deterministic scaffold; no LLM generation used",
        "used_chunk_ids": [item["chunk_id"] for item in citations],
        "citations": citations,
    }


def build_trace(
    *,
    case: TraceCase,
    chunks: list[dict[str, Any]],
    bm25: BM25Index,
    embedder: SentenceTransformer,
    reranker: CrossEncoder,
    client: QdrantClient,
    collection: str,
    top_k: int,
    candidate_k: int,
) -> dict[str, Any]:
    if detect_pii_request(case.query):
        hybrid_hits: list[SearchHit] = []
        rerank_hits: list[SearchHit] = []
    else:
        hybrid_hits, rerank_hits = retrieve(
            query=case.query,
            chunks=chunks,
            bm25=bm25,
            embedder=embedder,
            reranker=reranker,
            client=client,
            collection=collection,
            top_k=top_k,
            candidate_k=candidate_k,
        )

    answer = answer_from_evidence(case, rerank_hits)
    return {
        "trace_id": case.trace_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "query": case.query,
        "category": case.category,
        "expected_status": case.expected_status,
        "retrieval_policy": {
            "fast_mode": "dense + BM25 + RRF",
            "accuracy_mode": "cross-encoder rerank over tuned Hybrid candidates",
            "embedding_model": MODEL_ID,
            "reranker_model": DEFAULT_RERANKER,
            "collection": collection,
            "candidate_k": candidate_k,
            "top_k": top_k,
        },
        "hybrid_candidates": [citation(hit) for hit in hybrid_hits],
        "final_evidence": [citation(hit) for hit in rerank_hits],
        "answer": answer,
        "human_review_required": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--candidate-k", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    bm25 = BM25Index(chunks)
    embedder = SentenceTransformer(MODEL_ID)
    reranker = CrossEncoder(DEFAULT_RERANKER)
    client = QdrantClient(url=args.qdrant_url, check_compatibility=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for case in TRACE_CASES:
        trace = build_trace(
            case=case,
            chunks=chunks,
            bm25=bm25,
            embedder=embedder,
            reranker=reranker,
            client=client,
            collection=args.collection,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
        )
        out_path = args.out_dir / f"{case.trace_id}.json"
        out_path.write_text(
            json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(out_path)

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
