"""Evaluate lightweight NetworkX graph-assisted retrieval on official questions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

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
DEFAULT_OUT = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_official-graph-assisted-eval.tsv"

TOPICS = {
    "DSR": ["DSR", "총부채원리금상환비율"],
    "DTI": ["DTI", "新DTI", "신DTI"],
    "RTI": ["RTI", "임대업 이자상환비율"],
    "LTI": ["LTI", "소득대비대출비율"],
    "CREDIT_SCORE": ["신용등급", "점수제", "개인신용평가"],
    "NON_FINANCIAL": ["비금융정보"],
    "OVERDUE": ["연체정보", "단기연체", "장기연체"],
    "INCOME": ["소득 산정", "인정소득", "신고소득", "증빙소득"],
    "DEBT": ["부채 산정", "상환부담", "대출 원리금"],
}


def node_id(kind: str, value: str) -> str:
    return f"{kind}:{value}"


def chunk_sort_key(chunk: dict[str, Any]) -> tuple[int, int, str]:
    return (
        int(chunk.get("page_start") or 0),
        int(chunk.get("page_end") or 0),
        str(chunk.get("chunk_id") or ""),
    )


def build_document_graph(chunks: list[dict[str, Any]]) -> nx.DiGraph:
    graph = nx.DiGraph()
    by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        document_id = chunk["document_id"]
        section = section_text(chunk)
        section_id = f"{document_id}::{section}"

        graph.add_node(node_id("document", document_id), type="Document", document_id=document_id)
        graph.add_node(
            node_id("section", section_id),
            type="Section",
            document_id=document_id,
            section=section,
        )
        graph.add_node(
            node_id("chunk", chunk_id),
            type="Chunk",
            chunk_id=chunk_id,
            document_id=document_id,
            section=section,
        )
        graph.add_edge(node_id("document", document_id), node_id("section", section_id), type="CONTAINS")
        graph.add_edge(node_id("section", section_id), node_id("chunk", chunk_id), type="CONTAINS")
        graph.add_edge(node_id("chunk", chunk_id), node_id("section", section_id), type="IN_SECTION")

        searchable_text = " ".join(
            [
                str(chunk.get("document_title") or ""),
                section,
                str(chunk.get("display_text") or ""),
            ]
        )
        for topic, aliases in TOPICS.items():
            if any(alias.lower() in searchable_text.lower() for alias in aliases):
                graph.add_node(node_id("topic", topic), type="Topic", topic=topic)
                graph.add_edge(node_id("chunk", chunk_id), node_id("topic", topic), type="MENTIONS_TOPIC")
                graph.add_edge(node_id("topic", topic), node_id("chunk", chunk_id), type="MENTIONED_BY")

        by_document[document_id].append(chunk)

    for document_chunks in by_document.values():
        ordered = sorted(document_chunks, key=chunk_sort_key)
        for previous, current in zip(ordered, ordered[1:]):
            prev_id = node_id("chunk", previous["chunk_id"])
            curr_id = node_id("chunk", current["chunk_id"])
            graph.add_edge(prev_id, curr_id, type="NEXT")
            graph.add_edge(curr_id, prev_id, type="PREVIOUS")

    return graph


def chunk_lookup(chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {chunk["chunk_id"]: chunk for chunk in chunks}


def related_chunk_ids(graph: nx.DiGraph, seed_chunk_id: str, max_same_section: int = 2) -> list[str]:
    seed_node = node_id("chunk", seed_chunk_id)
    related: list[str] = []

    for _, target, edge in graph.out_edges(seed_node, data=True):
        if edge.get("type") in {"NEXT", "PREVIOUS"} and graph.nodes[target].get("type") == "Chunk":
            related.append(graph.nodes[target]["chunk_id"])

    section_nodes = [
        target
        for _, target, edge in graph.out_edges(seed_node, data=True)
        if edge.get("type") == "IN_SECTION"
    ]
    for section_node in section_nodes:
        siblings = [
            graph.nodes[target]["chunk_id"]
            for _, target, edge in graph.out_edges(section_node, data=True)
            if edge.get("type") == "CONTAINS" and graph.nodes[target].get("type") == "Chunk"
        ]
        for sibling in siblings[:max_same_section]:
            if sibling != seed_chunk_id:
                related.append(sibling)

    seen: set[str] = set()
    deduped: list[str] = []
    for chunk_id in related:
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        deduped.append(chunk_id)
    return deduped


def section_parent(payload: dict[str, Any]) -> str:
    path = [str(part) for part in payload.get("section_path") or []]
    if len(path) <= 1:
        return section_text(payload)
    return " > ".join(path[:-1])


def query_topics(query: str) -> set[str]:
    query_lower = query.lower()
    return {
        topic
        for topic, aliases in TOPICS.items()
        if any(alias.lower() in query_lower for alias in aliases)
    }


def chunk_topics(payload: dict[str, Any]) -> set[str]:
    text = " ".join(
        [
            str(payload.get("document_title") or ""),
            section_text(payload),
            str(payload.get("display_text") or ""),
        ]
    ).lower()
    return {
        topic
        for topic, aliases in TOPICS.items()
        if any(alias.lower() in text for alias in aliases)
    }


def graph_expand(
    *,
    graph: nx.DiGraph,
    chunks_by_id: dict[str, dict[str, Any]],
    seed_hits: list[SearchHit],
    limit: int,
    expansion_per_seed: int,
) -> list[SearchHit]:
    by_id: dict[str, SearchHit] = {hit.chunk_id: hit for hit in seed_hits}
    expanded: list[SearchHit] = list(seed_hits)

    for seed in seed_hits:
        for related_id in related_chunk_ids(graph, seed.chunk_id)[:expansion_per_seed]:
            if related_id in by_id:
                continue
            payload = chunks_by_id[related_id]
            hit = SearchHit(
                chunk_id=related_id,
                score=max(seed.score - 0.01, 0.0),
                rank=len(expanded) + 1,
                payload=payload,
            )
            by_id[related_id] = hit
            expanded.append(hit)

    # Preserve seed ranking first; graph expansion is context enrichment, not a
    # license to override stronger retrieval evidence.
    return [
        SearchHit(chunk_id=hit.chunk_id, score=hit.score, rank=rank, payload=hit.payload)
        for rank, hit in enumerate(expanded[:limit], start=1)
    ]


def graph_rerank(
    *,
    graph: nx.DiGraph,
    chunks_by_id: dict[str, dict[str, Any]],
    seed_hits: list[SearchHit],
    limit: int,
    expansion_per_seed: int,
    query: str,
) -> list[SearchHit]:
    candidates: dict[str, SearchHit] = {hit.chunk_id: hit for hit in seed_hits}
    seed_ids = {hit.chunk_id for hit in seed_hits}
    seed_sections = {section_text(hit.payload) for hit in seed_hits[:2]}
    seed_parents = {section_parent(hit.payload) for hit in seed_hits[:2]}
    topics = query_topics(query)

    for seed in seed_hits:
        for distance, related_id in enumerate(
            related_chunk_ids(graph, seed.chunk_id)[:expansion_per_seed],
            start=1,
        ):
            if related_id in candidates:
                continue
            payload = chunks_by_id[related_id]
            candidates[related_id] = SearchHit(
                chunk_id=related_id,
                score=max(seed.score - 0.004 * distance, 0.0),
                rank=len(candidates) + 1,
                payload=payload,
            )

    reranked: list[SearchHit] = []
    for hit in candidates.values():
        payload = hit.payload
        score = hit.score
        section = section_text(payload)
        parent = section_parent(payload)
        hit_topics = chunk_topics(payload)

        if hit.chunk_id in seed_ids:
            score += 0.001
        if section in seed_sections:
            score += 0.0012
        elif parent and parent in seed_parents:
            score += 0.0007
        if topics and topics & hit_topics:
            score += 0.001
        if section == "제목/핵심 요약" and not any(term in query for term in ("핵심", "목적", "요약")):
            score -= 0.002

        reranked.append(
            SearchHit(chunk_id=hit.chunk_id, score=score, rank=hit.rank, payload=payload)
        )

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
    graph = build_document_graph(chunks)
    chunks_by_id = chunk_lookup(chunks)
    bm25 = BM25Index(chunks)
    model = SentenceTransformer(MODEL_ID)
    client = QdrantClient(url=args.qdrant_url, check_compatibility=True)

    print(
        f"graph: nodes={graph.number_of_nodes()} edges={graph.number_of_edges()} "
        f"chunks={len(chunks)}"
    )

    rows: list[dict[str, str]] = []
    for question in questions:
        dense_hits = dense_search(
            client=client,
            model=model,
            collection=args.collection,
            query=question["query"],
            limit=args.seed_k,
        )
        bm25_hits = bm25.search(question["query"], limit=args.seed_k)
        hybrid_hits = rrf(
            dense_hits,
            bm25_hits,
            limit=args.seed_k,
            rrf_k=args.rrf_k,
            dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
        )
        graph_hits = graph_expand(
            graph=graph,
            chunks_by_id=chunks_by_id,
            seed_hits=hybrid_hits,
            limit=args.top_k,
            expansion_per_seed=args.expansion_per_seed,
        )
        graph_rerank_hits = graph_rerank(
            graph=graph,
            chunks_by_id=chunks_by_id,
            seed_hits=hybrid_hits,
            limit=args.top_k,
            expansion_per_seed=args.expansion_per_seed,
            query=question["query"],
        )

        for method, hits in (
            ("hybrid", hybrid_hits[: args.top_k]),
            ("graph_assisted", graph_hits),
            ("graph_rerank", graph_rerank_hits),
        ):
            for hit in hits:
                rows.append(row_for_hit(question, method, hit))
    return rows


def print_summary(rows: list[dict[str, str]]) -> None:
    answerable_ids = {
        row["question_id"] for row in rows if row["expected_answerability"] == "answerable"
    }
    for method in ("hybrid", "graph_assisted", "graph_rerank"):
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
    parser.add_argument("--seed-k", type=int, default=5)
    parser.add_argument("--expansion-per-seed", type=int, default=2)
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
