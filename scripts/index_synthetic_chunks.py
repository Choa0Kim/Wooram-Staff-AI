"""Embed synthetic RAG chunks and upsert them into a Qdrant test collection."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer


MODEL_ID = "BAAI/bge-m3"
COLLECTION_NAME = "wooram_synthetic_bge_m3_v1"
QDRANT_URL = "http://localhost:6333"
QDRANT_POINT_NAMESPACE = uuid.UUID("6dca6f55-38a9-4c72-a99b-09d8ecfa03f8")

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_CHUNKS = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai" / "06_synthetic-chunks.jsonl"


def load_chunks(path: Path) -> list[dict[str, Any]]:
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not chunks:
        raise SystemExit(f"no chunks found: {path}")
    return chunks


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(QDRANT_POINT_NAMESPACE, chunk_id))


def payload_for(chunk: dict[str, Any]) -> dict[str, Any]:
    payload = {
        key: value
        for key, value in chunk.items()
        if key not in {"embedding_text", "display_text"}
    }
    payload["display_text_preview"] = chunk["display_text"][:500]
    payload["embedding_model_id"] = MODEL_ID
    return payload


def ensure_collection(client: QdrantClient, collection: str, vector_size: int, recreate: bool) -> None:
    exists = client.collection_exists(collection)
    if exists and recreate:
        client.delete_collection(collection)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    model = SentenceTransformer(MODEL_ID)
    texts = [chunk["embedding_text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    vector_size = len(vectors[0])
    client = QdrantClient(url=args.qdrant_url, check_compatibility=True)
    ensure_collection(client, args.collection, vector_size, args.recreate)

    points = [
        PointStruct(
            id=point_id(chunk["chunk_id"]),
            vector=vector.tolist(),
            payload=payload_for(chunk),
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    client.upsert(collection_name=args.collection, points=points, wait=True)

    count = client.count(collection_name=args.collection, exact=True).count
    print(f"collection={args.collection}")
    print(f"model={MODEL_ID}")
    print(f"vector_size={vector_size}")
    print(f"upserted={len(points)}")
    print(f"collection_count={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
