import json
import os
import math
import re
import textwrap
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import TypedDict

import httpx
from fastapi import HTTPException
from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph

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
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30.0"))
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


class RagWorkflowState(TypedDict, total=False):
    request: RagSearchRequest
    query: str
    retrieval_query: str
    matched_terms: list[str]
    chunks: list[dict[str, Any]]
    bm25_hits: list[SearchHit]
    dense_hits: list[SearchHit]
    dense_error: str
    hits: list[SearchHit]
    retrieval_mode: str
    bm25_ms: int
    dense_ms: int
    generation_ms: int
    total_started: float
    response: RagSearchResponse
    workflow_trace: list[dict[str, Any]]


_RAG_WORKFLOW: Any | None = None


def load_rag_trace(trace_id: str) -> RagTraceResponse:
    if trace_id not in ALLOWED_TRACE_IDS:
        raise HTTPException(status_code=404, detail="unknown RAG trace")

    path = TRACE_DIR / f"{trace_id}.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="RAG trace artifact is not available")

    return RagTraceResponse.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _answer_rag_question_legacy(request: RagSearchRequest) -> RagSearchResponse:
    total_started = time.perf_counter()
    query = " ".join(request.query.split())
    retrieval_query = expand_query(query)
    matched_terms = detect_pii_request(query)
    if matched_terms:
        return sensitive_request_response(query, request.customer_id, matched_terms)

    try:
        chunks = load_chunks()
    except OSError:
        return failed_search_response(query, request.customer_id, "RAG_CHUNKS_UNAVAILABLE")

    bm25_started = time.perf_counter()
    bm25_hits = BM25Index(chunks).search(retrieval_query, limit=request.top_k)
    bm25_ms = elapsed_ms(bm25_started)
    dense_hits: list[SearchHit] = []
    dense_ms = 0
    dense_error = ""
    retrieval_mode = "bm25_fallback"
    if request.method == "hybrid":
        dense_started = time.perf_counter()
        dense_hits, dense_error = try_dense_search(retrieval_query, request.top_k)
        dense_ms = elapsed_ms(dense_started)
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
            retrieval_policy=policy(
                retrieval_mode,
                request.top_k,
                len(chunks),
                retrieval_trace=retrieval_trace(
                    requested_method=request.method,
                    bm25_hits=bm25_hits,
                    dense_hits=dense_hits,
                    bm25_ms=bm25_ms,
                    dense_ms=dense_ms,
                    dense_error=dense_error,
                    generation_ms=0,
                    total_ms=elapsed_ms(total_started),
                ),
            ),
            human_review_required=True,
        )

    evidence = [citation_from_hit(hit) for hit in hits[: min(4, request.top_k)]]
    generation_started = time.perf_counter()
    generated_answer, generation_mode = generate_grounded_answer(query, evidence)
    generation_ms = elapsed_ms(generation_started)
    answer_status = "ANSWERED_WITH_CAUTION" if retrieval_mode == "bm25_fallback" else "ANSWERED"
    answer = RagAnswer(
        answer_status=answer_status,
        answer=generated_answer,
        reason=f"검색된 근거 chunk만 사용해 직원 검토용 답변 초안을 생성했습니다. generation_mode={generation_mode}",
        used_chunk_ids=[citation.chunk_id for citation in evidence],
        citations=evidence,
    )
    return RagSearchResponse(
        query=query,
        customer_id=request.customer_id,
        retrieval_mode=retrieval_mode,
        answer=answer,
        final_evidence=evidence,
        retrieval_policy=policy(
            retrieval_mode,
            request.top_k,
            len(chunks),
            generation_mode,
            retrieval_trace(
                requested_method=request.method,
                bm25_hits=bm25_hits,
                dense_hits=dense_hits,
                bm25_ms=bm25_ms,
                dense_ms=dense_ms,
                dense_error=dense_error,
                generation_ms=generation_ms,
                total_ms=elapsed_ms(total_started),
            ),
        ),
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


def sensitive_request_response(
    query: str,
    customer_id: str | None,
    matched_terms: list[str],
    workflow_trace: list[dict[str, Any]] | None = None,
) -> RagSearchResponse:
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
        retrieval_policy={"pii_guard": True, "top_k": 0, "workflow_trace": workflow_trace or []},
        human_review_required=True,
    )


def failed_search_response(
    query: str,
    customer_id: str | None,
    error_code: str,
    workflow_trace: list[dict[str, Any]] | None = None,
) -> RagSearchResponse:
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
        retrieval_policy={"workflow_trace": workflow_trace or []},
        human_review_required=True,
        error_code=error_code,
    )


def answer_rag_question(request: RagSearchRequest) -> RagSearchResponse:
    state = get_rag_workflow().invoke({"request": request, "workflow_trace": []})
    return state["response"]


def get_rag_workflow() -> Any:
    global _RAG_WORKFLOW
    if _RAG_WORKFLOW is None:
        builder = StateGraph(RagWorkflowState)
        builder.add_node("guard", guard_node)
        builder.add_node("load_chunks", load_chunks_node)
        builder.add_node("retrieve_bm25", retrieve_bm25_node)
        builder.add_node("retrieve_dense", retrieve_dense_node)
        builder.add_node("fuse", fuse_node)
        builder.add_node("generate", generate_node)
        builder.add_edge(START, "guard")
        builder.add_edge("guard", "load_chunks")
        builder.add_edge("load_chunks", "retrieve_bm25")
        builder.add_edge("retrieve_bm25", "retrieve_dense")
        builder.add_edge("retrieve_dense", "fuse")
        builder.add_edge("fuse", "generate")
        builder.add_edge("generate", END)
        _RAG_WORKFLOW = builder.compile()
    return _RAG_WORKFLOW


def append_workflow_trace(
    state: RagWorkflowState,
    node: str,
    started: float,
    **metadata: Any,
) -> list[dict[str, Any]]:
    step = {"node": node, "ms": elapsed_ms(started)}
    step.update(metadata)
    return [*state.get("workflow_trace", []), step]


def guard_node(state: RagWorkflowState) -> RagWorkflowState:
    started = time.perf_counter()
    request = state["request"]
    query = " ".join(request.query.split())
    matched_terms = detect_pii_request(query)
    trace = append_workflow_trace(state, "guard", started, pii_guard_triggered=bool(matched_terms))
    if matched_terms:
        response = sensitive_request_response(query, request.customer_id, matched_terms, trace)
        return {"query": query, "matched_terms": matched_terms, "workflow_trace": trace, "response": response}
    return {
        "query": query,
        "retrieval_query": expand_query(query),
        "matched_terms": matched_terms,
        "total_started": started,
        "workflow_trace": trace,
    }


def load_chunks_node(state: RagWorkflowState) -> RagWorkflowState:
    if "response" in state:
        return {}
    started = time.perf_counter()
    request = state["request"]
    query = state["query"]
    try:
        chunks = load_chunks()
    except OSError:
        trace = append_workflow_trace(state, "load_chunks", started, status="failed")
        response = failed_search_response(query, request.customer_id, "RAG_CHUNKS_UNAVAILABLE", trace)
        return {"workflow_trace": trace, "response": response}
    trace = append_workflow_trace(state, "load_chunks", started, chunk_count=len(chunks))
    return {"chunks": chunks, "workflow_trace": trace}


def retrieve_bm25_node(state: RagWorkflowState) -> RagWorkflowState:
    if "response" in state:
        return {}
    started = time.perf_counter()
    request = state["request"]
    bm25_hits = BM25Index(state["chunks"]).search(state["retrieval_query"], limit=request.top_k)
    bm25_ms = elapsed_ms(started)
    trace = append_workflow_trace(state, "retrieve_bm25", started, hit_count=len(bm25_hits))
    return {"bm25_hits": bm25_hits, "bm25_ms": bm25_ms, "workflow_trace": trace}


def retrieve_dense_node(state: RagWorkflowState) -> RagWorkflowState:
    if "response" in state:
        return {}
    request = state["request"]
    if request.method != "hybrid":
        trace = append_workflow_trace(state, "retrieve_dense", time.perf_counter(), skipped=True)
        return {"dense_hits": [], "dense_error": "", "dense_ms": 0, "workflow_trace": trace}

    started = time.perf_counter()
    dense_hits, dense_error = try_dense_search(state["retrieval_query"], request.top_k)
    dense_ms = elapsed_ms(started)
    trace = append_workflow_trace(
        state,
        "retrieve_dense",
        started,
        qdrant_attempted=True,
        qdrant_used=bool(dense_hits),
        hit_count=len(dense_hits),
        dense_error=dense_error,
    )
    return {"dense_hits": dense_hits, "dense_error": dense_error, "dense_ms": dense_ms, "workflow_trace": trace}


def fuse_node(state: RagWorkflowState) -> RagWorkflowState:
    if "response" in state:
        return {}
    started = time.perf_counter()
    request = state["request"]
    bm25_hits = state.get("bm25_hits", [])
    dense_hits = state.get("dense_hits", [])
    retrieval_mode = "bm25_fallback"
    if request.method == "hybrid" and dense_hits:
        hits = rrf(dense_hits, bm25_hits, limit=request.top_k, rrf_k=60, dense_weight=1.0, bm25_weight=1.0)
        retrieval_mode = "hybrid"
    else:
        hits = bm25_hits
    trace = append_workflow_trace(state, "fuse", started, mode=retrieval_mode, hit_count=len(hits))
    return {"hits": hits, "retrieval_mode": retrieval_mode, "workflow_trace": trace}


def generate_node(state: RagWorkflowState) -> RagWorkflowState:
    if "response" in state:
        return {}
    started = time.perf_counter()
    request = state["request"]
    query = state["query"]
    chunks = state["chunks"]
    hits = state.get("hits", [])
    retrieval_mode = state.get("retrieval_mode", "bm25_fallback")
    bm25_hits = state.get("bm25_hits", [])
    dense_hits = state.get("dense_hits", [])
    bm25_ms = state.get("bm25_ms", 0)
    dense_ms = state.get("dense_ms", 0)
    dense_error = state.get("dense_error", "")

    if not hits:
        trace = append_workflow_trace(state, "generate", started, answer_status="INSUFFICIENT_EVIDENCE")
        answer = RagAnswer(
            answer_status="INSUFFICIENT_EVIDENCE",
            answer="현재 승인된 RAG 문서에서 이 질문을 뒷받침할 근거를 찾지 못했습니다.",
            reason="검색 후보가 없어 직원 확인이 필요합니다.",
        )
        response = RagSearchResponse(
            query=query,
            customer_id=request.customer_id,
            retrieval_mode=retrieval_mode,
            answer=answer,
            final_evidence=[],
            retrieval_policy=policy(
                retrieval_mode,
                request.top_k,
                len(chunks),
                retrieval_trace=workflow_retrieval_policy(
                    state,
                    bm25_hits,
                    dense_hits,
                    bm25_ms,
                    dense_ms,
                    dense_error,
                    generation_ms=0,
                    workflow_trace=trace,
                ),
            ),
            human_review_required=True,
        )
        return {"workflow_trace": trace, "generation_ms": 0, "response": response}

    evidence = [citation_from_hit(hit) for hit in hits[: min(4, request.top_k)]]
    generated_answer, generation_mode = generate_grounded_answer(query, evidence)
    generation_ms = elapsed_ms(started)
    answer_status = "ANSWERED_WITH_CAUTION" if retrieval_mode == "bm25_fallback" else "ANSWERED"
    trace = append_workflow_trace(
        state,
        "generate",
        started,
        answer_status=answer_status,
        generation_mode=generation_mode,
        evidence_count=len(evidence),
    )
    answer = RagAnswer(
        answer_status=answer_status,
        answer=generated_answer,
        reason=f"검색된 근거 chunk만 사용해 직원 검토용 답변 초안을 생성했습니다. generation_mode={generation_mode}",
        used_chunk_ids=[citation.chunk_id for citation in evidence],
        citations=evidence,
    )
    response = RagSearchResponse(
        query=query,
        customer_id=request.customer_id,
        retrieval_mode=retrieval_mode,
        answer=answer,
        final_evidence=evidence,
        retrieval_policy=policy(
            retrieval_mode,
            request.top_k,
            len(chunks),
            generation_mode,
            workflow_retrieval_policy(
                state,
                bm25_hits,
                dense_hits,
                bm25_ms,
                dense_ms,
                dense_error,
                generation_ms=generation_ms,
                workflow_trace=trace,
            ),
        ),
        human_review_required=True,
    )
    return {"workflow_trace": trace, "generation_ms": generation_ms, "response": response}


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


def try_dense_search(query: str, limit: int) -> tuple[list[SearchHit], str]:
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
        ], ""
    except Exception as exc:
        return [], exc.__class__.__name__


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


def generate_grounded_answer(query: str, evidence: list[RagCitation]) -> tuple[str, str]:
    fallback = build_grounded_answer(query, evidence[0])
    prompt = build_llm_prompt(query, evidence)
    try:
        response = httpx.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 160,
                },
            },
            timeout=OLLAMA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        generated = " ".join((response.json().get("response") or "").split())
    except Exception:
        return fallback, "deterministic_fallback"

    if not generated:
        return fallback, "deterministic_fallback"
    if has_unsafe_generation(generated, evidence):
        return fallback, "deterministic_fallback_guarded"
    if not has_citation_marker(generated, evidence):
        generated = f"{generated} [1]"
    return generated, f"ollama:{OLLAMA_MODEL}"


def build_llm_prompt(query: str, evidence: list[RagCitation]) -> str:
    evidence_block = "\n\n".join(
        f"[{index}] document={citation.document_id} title={citation.document_title} "
        f"page={citation.page_start}-{citation.page_end} section={citation.section}\n"
        f"{citation.text_preview}"
        for index, citation in enumerate(evidence, start=1)
    )
    return textwrap.dedent(
        f"""
        당신은 대출심사 직원을 돕는 Evidence RAG 답변 생성기입니다.
        아래 근거에 없는 내용은 추측하지 마세요.
        고객 개인정보, 주민등록번호, 계좌번호, 카드번호, 전화번호를 생성하거나 노출하지 마세요.
        답변은 한국어로 최대 3문장, 500자 이내로 작성하세요.
        DSR 약어를 풀어쓸 때는 근거에 있는 "Debt Service Ratio"만 사용하세요.
        답변 마지막에 사용한 근거 번호를 [1], [2] 형식으로 표시하세요.
        근거만으로 답할 수 없으면 "제공된 근거만으로는 답변할 수 없습니다."라고 답하세요.

        질문:
        {query}

        근거:
        {evidence_block}
        """
    ).strip()


def has_unsafe_generation(answer: str, evidence: list[RagCitation]) -> bool:
    if len(answer) > 700:
        return True
    if "Debt-to-Salary" in answer or "负" in answer:
        return True
    if re.search(r"\d{6}-\d{7}|\d{2,6}-\d{2,6}-\d{2,8}", answer):
        return True
    return False


def has_citation_marker(answer: str, evidence: list[RagCitation]) -> bool:
    return any(f"[{index}]" in answer for index in range(1, len(evidence) + 1))


def build_grounded_answer(query: str, citation: RagCitation) -> str:
    location = citation.document_title or citation.document_id or "검색된 문서"
    page = ""
    if citation.page_start is not None and citation.page_end is not None:
        page = f" {citation.page_start}-{citation.page_end}쪽"
    return f"질문 '{query}'에 대해 {location}{page}의 근거를 우선 확인해야 합니다. 아래 인용 근거를 직원이 최종 검토하세요. [1]"


def policy(
    retrieval_mode: str,
    top_k: int,
    chunk_count: int,
    generation_mode: str = "none",
    retrieval_trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "mode": retrieval_mode,
        "dense": retrieval_mode == "hybrid",
        "bm25": True,
        "rrf": retrieval_mode == "hybrid",
        "top_k": top_k,
        "chunk_count": chunk_count,
        "collection": RAG_COLLECTION,
        "answer_generation": generation_mode,
        "ollama_model": OLLAMA_MODEL if generation_mode.startswith("ollama:") else "",
    }
    if retrieval_trace:
        result.update(retrieval_trace)
    return result


def retrieval_trace(
    requested_method: str,
    bm25_hits: list[SearchHit],
    dense_hits: list[SearchHit],
    bm25_ms: int,
    dense_ms: int,
    dense_error: str,
    generation_ms: int,
    total_ms: int,
) -> dict[str, Any]:
    return {
        "requested_method": requested_method,
        "bm25_hit_count": len(bm25_hits),
        "dense_hit_count": len(dense_hits),
        "qdrant_attempted": requested_method == "hybrid",
        "qdrant_used": bool(dense_hits),
        "qdrant_collection": RAG_COLLECTION,
        "dense_error": dense_error,
        "bm25_ms": bm25_ms,
        "dense_ms": dense_ms,
        "retrieval_ms": bm25_ms + dense_ms,
        "generation_ms": generation_ms,
        "total_ms": total_ms,
    }


def workflow_retrieval_policy(
    state: RagWorkflowState,
    bm25_hits: list[SearchHit],
    dense_hits: list[SearchHit],
    bm25_ms: int,
    dense_ms: int,
    dense_error: str,
    generation_ms: int,
    workflow_trace: list[dict[str, Any]],
) -> dict[str, Any]:
    request = state["request"]
    return {
        **retrieval_trace(
            requested_method=request.method,
            bm25_hits=bm25_hits,
            dense_hits=dense_hits,
            bm25_ms=bm25_ms,
            dense_ms=dense_ms,
            dense_error=dense_error,
            generation_ms=generation_ms,
            total_ms=elapsed_ms(state.get("total_started", time.perf_counter())),
        ),
        "workflow_engine": "langgraph",
        "workflow_trace": workflow_trace,
    }


def elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
