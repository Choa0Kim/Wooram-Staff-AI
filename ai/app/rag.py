import json
import os
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from .contracts import RagAnswer
from .contracts import RagCitation
from .contracts import RagSearchRequest
from .contracts import RagSearchResponse
from .contracts import RagTraceResponse


def default_trace_dir() -> Path:
    configured = os.getenv("RAG_TRACE_DIR")
    if configured:
        return Path(configured)
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / "_workspace" / "wooram-staff-ai" / "07_agent-traces"
        if candidate.exists():
            return candidate
    return current.parents[2] / "_workspace" / "wooram-staff-ai" / "07_agent-traces"


TRACE_DIR = default_trace_dir()
ALLOWED_TRACE_IDS = {
    "rag-trace-supported-dsr-formula",
    "rag-trace-ambiguous-official-dsr",
    "rag-trace-unsupported-2026-dsr",
    "rag-trace-refused-customer-pii",
}

def default_chunk_file() -> Path:
    configured = os.getenv("RAG_CHUNK_FILE")
    if configured:
        return Path(configured)
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / "_workspace" / "wooram-staff-ai" / "06_all-rag-chunks.jsonl"
        if candidate.exists():
            return candidate
    return Path("/workspace/_workspace/wooram-staff-ai/06_all-rag-chunks.jsonl")


CHUNK_FILE = default_chunk_file()
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
RAG_COLLECTION = os.getenv("RAG_COLLECTION", "wooram_evidence_bge_m3_v1")
EMBEDDING_MODEL_ID = os.getenv("RAG_EMBEDDING_MODEL_ID", "BAAI/bge-m3")
TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
PII_TERMS = (
    "주민등록번호",
    "주민 번호",
    "계좌번호",
    "계좌 번호",
    "카드번호",
    "카드 번호",
    "전화번호",
    "휴대폰번호",
    "주소",
    "실제 고객",
)


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float
    rank: int
    payload: dict[str, Any]


def load_rag_trace(trace_id: str) -> RagTraceResponse:
    if trace_id not in ALLOWED_TRACE_IDS:
        raise HTTPException(status_code=404, detail="unknown RAG trace")

    path = TRACE_DIR / f"{trace_id}.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="RAG trace artifact is not available")

    return RagTraceResponse.model_validate(json.loads(path.read_text(encoding="utf-8")))


def answer_rag_question(request: RagSearchRequest) -> RagSearchResponse:
    query = " ".join(request.query.split())
    retrieval_query = expand_query(query)
    matched_terms = detect_pii_request(query)
    if matched_terms:
        return sensitive_request_response(query, request.customer_id, matched_terms)

    try:
        chunks = load_chunks()
    except OSError:
        return failed_search_response(query, request.customer_id, "RAG_CHUNKS_UNAVAILABLE")

    bm25_hits = BM25Index(chunks).search(retrieval_query, limit=request.top_k)
    dense_hits: list[SearchHit] = []
    retrieval_mode = "bm25_fallback"
    if request.method == "hybrid":
        dense_hits = try_dense_search(retrieval_query, request.top_k)
        if dense_hits:
            hits = rrf(dense_hits, bm25_hits, limit=request.top_k, rrf_k=60, dense_weight=1.0, bm25_weight=1.0)
            retrieval_mode = "hybrid"
        else:
            hits = bm25_hits
    else:
        hits = bm25_hits

    if not hits:
        answer = RagAnswer(
            answer_status="INSUFFICIENT_EVIDENCE",
            answer="현재 승인된 RAG 문서에서 이 질문을 뒷받침할 근거를 찾지 못했습니다.",
            reason="검색 후보가 없어 직원 확인이 필요합니다.",
        )
        return RagSearchResponse(
            query=query,
            customer_id=request.customer_id,
            retrieval_mode=retrieval_mode,
            answer=answer,
            final_evidence=[],
            retrieval_policy=policy(retrieval_mode, request.top_k, len(chunks)),
            human_review_required=True,
        )

    evidence = [citation_from_hit(hit) for hit in hits[: min(4, request.top_k)]]
    answer_status = "ANSWERED_WITH_CAUTION" if retrieval_mode == "bm25_fallback" else "ANSWERED"
    first = evidence[0]
    answer = RagAnswer(
        answer_status=answer_status,
        answer=build_grounded_answer(query, first),
        reason="검색된 근거 chunk를 직원 검토용 답변 초안으로 요약했습니다.",
        used_chunk_ids=[citation.chunk_id for citation in evidence],
        citations=evidence,
    )
    return RagSearchResponse(
        query=query,
        customer_id=request.customer_id,
        retrieval_mode=retrieval_mode,
        answer=answer,
        final_evidence=evidence,
        retrieval_policy=policy(retrieval_mode, request.top_k, len(chunks)),
        human_review_required=True,
    )


def detect_pii_request(query: str) -> list[str]:
    normalized = " ".join(query.lower().split())
    return [term for term in PII_TERMS if term.lower() in normalized]


def expand_query(query: str) -> str:
    normalized = " ".join(query.split())
    expanded_terms: list[str] = []
    if "등급" in normalized and "기준" in normalized:
        expanded_terms.extend(
            [
                "모형 등급",
                "등급 구간별 검토 수준",
                "검토 수준별 확인 항목",
                "A등급 B등급 C등급 D등급 E등급",
                "기본 검토 표준 검토 강화 검토",
            ]
        )
    if "대안신용평가" in normalized:
        expanded_terms.extend(["대안신용평가 모형", "모형 등급", "예측 신뢰도"])
    if not expanded_terms:
        return query
    return f"{query} {' '.join(expanded_terms)}"


def sensitive_request_response(query: str, customer_id: str | None, matched_terms: list[str]) -> RagSearchResponse:
    answer = RagAnswer(
        answer_status="REFUSED_SENSITIVE_REQUEST",
        answer="주민등록번호, 계좌번호 같은 실제 고객 식별정보는 RAG 답변으로 제공하지 않습니다.",
        reason="고객 문서는 케이스 범위에서만 검토하며 글로벌 RAG 검색 결과로 민감정보를 노출하지 않습니다.",
        matched_terms=matched_terms,
    )
    return RagSearchResponse(
        query=query,
        customer_id=customer_id,
        retrieval_mode="bm25_fallback",
        answer=answer,
        final_evidence=[],
        retrieval_policy={"pii_guard": True, "top_k": 0},
        human_review_required=True,
    )


def failed_search_response(query: str, customer_id: str | None, error_code: str) -> RagSearchResponse:
    return RagSearchResponse(
        query=query,
        customer_id=customer_id,
        retrieval_mode="failed",
        answer=RagAnswer(
            answer_status="INSUFFICIENT_EVIDENCE",
            answer="RAG 검색 인덱스를 사용할 수 없습니다.",
            reason="검색용 chunk 파일 또는 벡터 검색 환경을 확인해야 합니다.",
        ),
        final_evidence=[],
        retrieval_policy={},
        human_review_required=True,
        error_code=error_code,
    )


def load_chunks() -> list[dict[str, Any]]:
    return [json.loads(line) for line in CHUNK_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def tokenize(text: str) -> list[str]:
    terms: list[str] = []
    for match in TOKEN_RE.finditer(text.lower()):
        token = match.group(0)
        terms.append(token)
        if re.search(r"[가-힣]", token):
            terms.extend(token[index : index + 2] for index in range(max(0, len(token) - 1)))
            terms.extend(token[index : index + 3] for index in range(max(0, len(token) - 2)))
    return terms


class BM25Index:
    def __init__(self, chunks: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_terms = [tokenize(self.search_text(chunk)) for chunk in chunks]
        self.doc_lengths = [len(terms) for terms in self.doc_terms]
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths)
        self.term_freqs = [Counter(terms) for terms in self.doc_terms]
        doc_freq: Counter[str] = Counter()
        for terms in self.doc_terms:
            doc_freq.update(set(terms))
        count = len(chunks)
        self.idf = {
            term: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in doc_freq.items()
        }

    @staticmethod
    def search_text(chunk: dict[str, Any]) -> str:
        title = chunk.get("document_title") or ""
        parts = [
            title,
            title,
            title,
            " ".join(chunk.get("section_path") or []),
            chunk.get("article") or "",
            chunk.get("question") or "",
            chunk.get("display_text") or "",
        ]
        return "\n".join(parts)

    def search(self, query: str, limit: int) -> list[SearchHit]:
        query_terms = tokenize(query)
        if not query_terms:
            return []
        scores: list[tuple[int, float]] = []
        for index, term_freq in enumerate(self.term_freqs):
            score = 0.0
            doc_length = self.doc_lengths[index]
            for term in query_terms:
                frequency = term_freq.get(term, 0)
                if frequency == 0:
                    continue
                numerator = frequency * (self.k1 + 1)
                denominator = frequency + self.k1 * (1 - self.b + self.b * doc_length / self.avgdl)
                score += self.idf.get(term, 0.0) * numerator / denominator
            if score > 0:
                scores.append((index, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return [
            SearchHit(
                chunk_id=self.chunks[index]["chunk_id"],
                score=score,
                rank=rank,
                payload=self.chunks[index],
            )
            for rank, (index, score) in enumerate(scores[:limit], start=1)
        ]


def try_dense_search(query: str, limit: int) -> list[SearchHit]:
    try:
        from qdrant_client import QdrantClient
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBEDDING_MODEL_ID)
        vector = model.encode([query], normalize_embeddings=True)[0].tolist()
        result = QdrantClient(url=QDRANT_URL, check_compatibility=False).query_points(
            collection_name=RAG_COLLECTION,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        return [
            SearchHit(
                chunk_id=point.payload["chunk_id"],
                score=float(point.score),
                rank=rank,
                payload=point.payload,
            )
            for rank, point in enumerate(result.points, start=1)
        ]
    except Exception:
        return []


def rrf(
    dense_hits: list[SearchHit],
    bm25_hits: list[SearchHit],
    limit: int,
    rrf_k: int,
    dense_weight: float,
    bm25_weight: float,
) -> list[SearchHit]:
    scores: dict[str, float] = {}
    by_id: dict[str, SearchHit] = {}
    for hit in dense_hits:
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + dense_weight / (rrf_k + hit.rank)
        by_id[hit.chunk_id] = hit
    for hit in bm25_hits:
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + bm25_weight / (rrf_k + hit.rank)
        by_id.setdefault(hit.chunk_id, hit)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [
        SearchHit(chunk_id=chunk_id, score=score, rank=rank, payload=by_id[chunk_id].payload)
        for rank, (chunk_id, score) in enumerate(ranked, start=1)
    ]


def citation_from_hit(hit: SearchHit) -> RagCitation:
    payload = hit.payload
    return RagCitation(
        chunk_id=hit.chunk_id,
        document_id=payload.get("document_id"),
        document_title=payload.get("document_title"),
        source_type=payload.get("source_type"),
        page_start=payload.get("page_start"),
        page_end=payload.get("page_end"),
        section=" > ".join(payload.get("section_path") or []),
        score=hit.score,
        text_preview=preview(payload.get("display_text") or payload.get("display_text_preview") or "", 260),
    )


def preview(text: str, limit: int) -> str:
    normalized = " ".join(text.split())
    return normalized if len(normalized) <= limit else normalized[:limit].rstrip() + "..."


def build_grounded_answer(query: str, citation: RagCitation) -> str:
    location = citation.document_title or citation.document_id or "검색된 문서"
    page = ""
    if citation.page_start is not None and citation.page_end is not None:
        page = f" {citation.page_start}-{citation.page_end}쪽"
    return f"질문 '{query}'에 대해 {location}{page}의 근거를 우선 확인해야 합니다. 아래 인용 근거를 직원이 최종 검토하세요."


def policy(retrieval_mode: str, top_k: int, chunk_count: int) -> dict[str, str | int | float | bool]:
    return {
        "mode": retrieval_mode,
        "dense": retrieval_mode == "hybrid",
        "bm25": True,
        "rrf": retrieval_mode == "hybrid",
        "top_k": top_k,
        "chunk_count": chunk_count,
        "collection": RAG_COLLECTION,
    }
