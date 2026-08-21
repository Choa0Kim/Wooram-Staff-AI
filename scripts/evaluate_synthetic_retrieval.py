"""Evaluate dense-only and hybrid retrieval on the synthetic RAG golden set."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from index_synthetic_chunks import COLLECTION_NAME, MODEL_ID, QDRANT_URL


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_CHUNKS = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_synthetic-chunks.jsonl"
DEFAULT_GOLDEN = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_rag-golden-questions.tsv"
DEFAULT_OUT = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_rag-eval.tsv"

TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float
    rank: int
    payload: dict[str, Any]


def load_chunks(path: Path) -> list[dict[str, Any]]:
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not chunks:
        raise SystemExit(f"no chunks found: {path}")
    return chunks


def load_questions(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise SystemExit(f"no golden questions found: {path}")
    return rows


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
        self.doc_terms = [tokenize(self._search_text(chunk)) for chunk in chunks]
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
    def _search_text(chunk: dict[str, Any]) -> str:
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


def dense_search(
    *,
    client: QdrantClient,
    model: SentenceTransformer,
    collection: str,
    query: str,
    limit: int,
) -> list[SearchHit]:
    vector = model.encode([query], normalize_embeddings=True)[0].tolist()
    result = client.query_points(
        collection_name=collection,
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


def rrf(
    dense_hits: list[SearchHit],
    bm25_hits: list[SearchHit],
    limit: int,
    rrf_k: int,
    dense_weight: float,
    bm25_weight: float,
) -> list[SearchHit]:
    scores: defaultdict[str, float] = defaultdict(float)
    by_id: dict[str, SearchHit] = {}
    for hit in dense_hits:
        scores[hit.chunk_id] += dense_weight / (rrf_k + hit.rank)
        by_id[hit.chunk_id] = hit
    for hit in bm25_hits:
        scores[hit.chunk_id] += bm25_weight / (rrf_k + hit.rank)
        by_id.setdefault(hit.chunk_id, hit)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [
        SearchHit(
            chunk_id=chunk_id,
            score=score,
            rank=rank,
            payload=by_id[chunk_id].payload,
        )
        for rank, (chunk_id, score) in enumerate(ranked, start=1)
    ]


def expected_articles(value: str) -> list[str]:
    if value in {"", "none"}:
        return []
    return [part.strip() for part in value.split(";") if part.strip()]


def hit_matches(row: dict[str, str], hit: SearchHit | None) -> bool:
    if hit is None or row["expected_answerability"] != "answerable":
        return False
    payload = hit.payload
    if payload.get("document_id") != row["expected_document_id"]:
        return False
    articles = expected_articles(row["expected_article"])
    if not articles:
        return True
    actual_article = str(payload.get("article") or "")
    actual_question = str(payload.get("question") or "")
    actual_section = " ".join(str(part) for part in payload.get("section_path") or [])
    acceptable = row.get("acceptable_evidence", "")
    actual_values = [actual_article, actual_question, actual_section]

    if actual_article == "부칙 전체" and any(expected.startswith("부칙") for expected in articles):
        return True

    if actual_question and actual_question.split(".", 1)[0] in acceptable:
        return True

    return any(
        expected in actual or actual in expected
        for expected in articles
        for actual in actual_values
        if actual
    )


def any_hit_matches(row: dict[str, str], hits: list[SearchHit]) -> bool:
    return any(hit_matches(row, hit) for hit in hits)


def summarize_hit(hit: SearchHit | None) -> dict[str, str]:
    if hit is None:
        return {
            "chunk_id": "",
            "document_id": "",
            "article": "",
            "chunk_type": "",
            "score": "",
        }
    payload = hit.payload
    return {
        "chunk_id": hit.chunk_id,
        "document_id": str(payload.get("document_id", "")),
        "article": str(payload.get("article") or payload.get("question") or ""),
        "chunk_type": str(payload.get("chunk_type", "")),
        "score": f"{hit.score:.6f}",
    }


def evaluate(args: argparse.Namespace) -> list[dict[str, str]]:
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

        for method, hits in (
            ("dense", dense_hits),
            ("bm25", bm25_hits),
            ("hybrid_rrf", hybrid_hits),
        ):
            top = summarize_hit(hits[0] if hits else None)
            rows.append(
                {
                    "question_id": question["question_id"],
                    "category": question["category"],
                    "method": method,
                    "expected_answerability": question["expected_answerability"],
                    "expected_document_id": question["expected_document_id"],
                    "expected_article": question["expected_article"],
                    "top1_hit": str(hit_matches(question, hits[0] if hits else None)).lower(),
                    "top3_hit": str(any_hit_matches(question, hits[:3])).lower(),
                    "top_k_hit": str(any_hit_matches(question, hits)).lower(),
                    "top_chunk_id": top["chunk_id"],
                    "top_document_id": top["document_id"],
                    "top_article": top["article"],
                    "top_chunk_type": top["chunk_type"],
                    "top_score": top["score"],
                }
            )
    return rows


def print_summary(rows: list[dict[str, str]]) -> None:
    answerable = [row for row in rows if row["expected_answerability"] == "answerable"]
    by_method = sorted({row["method"] for row in rows})
    for method in by_method:
        method_rows = [row for row in answerable if row["method"] == method]
        if not method_rows:
            continue
        top1 = sum(row["top1_hit"] == "true" for row in method_rows)
        top3 = sum(row["top3_hit"] == "true" for row in method_rows)
        topk = sum(row["top_k_hit"] == "true" for row in method_rows)
        total = len(method_rows)
        print(f"{method}: top1={top1}/{total} top3={top3}/{total} top_k={topk}/{total}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.25)
    args = parser.parse_args()

    rows = evaluate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question_id",
        "category",
        "method",
        "expected_answerability",
        "expected_document_id",
        "expected_article",
        "top1_hit",
        "top3_hit",
        "top_k_hit",
        "top_chunk_id",
        "top_document_id",
        "top_article",
        "top_chunk_type",
        "top_score",
    ]
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {args.out}")
    print_summary(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
