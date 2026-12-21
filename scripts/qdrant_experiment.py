from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from rag.ingestion.loader import load_knowledge_base
from rag.ingestion.splitter import split_documents

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QDRANT_PATH = PROJECT_ROOT / ".qdrant" / "data"
MANIFEST_DIR = PROJECT_ROOT / ".qdrant" / "manifests"

EMBED_BATCH_SIZE = 8
UPSERT_BATCH_SIZE = 32
TOP_K = 5
load_dotenv(PROJECT_ROOT / ".env")


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"缺少环境变量：{name}")
    return value


def point_id_for(chunk_id: str) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"beijing-attractions-rag:{chunk_id}")


def main() -> None:
    started_at = datetime.now(UTC)
    build_id = started_at.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    collection_name = f"beijing_attractions_{build_id}"

    embedding_model = OpenAIEmbeddings(
        api_key=require_env("SILICONFLOW_API_KEY"),
        base_url=require_env("SILICONFLOW_BASE_URL"),
        model=require_env("EMBEDDING_MODEL"),
        check_embedding_ctx_length=False,
    )

    documents = load_knowledge_base(PROJECT_ROOT)
    chunks = split_documents(documents)
    texts = [chunk.page_content for chunk in chunks]

    vectors: list[list[float]] = []

    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        vectors.extend(embedding_model.embed_documents(batch))

    if len(vectors) != len(chunks):
        raise RuntimeError("向量数量与 Chunk 数量不一致")

    vector_size = len(vectors[0])
    if any(len(vector) != vector_size for vector in vectors):
        raise RuntimeError("返回了不同维度的向量")

    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(QDRANT_PATH))

    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )
        points: list[PointStruct] = []

        for chunk, vector in zip(chunks, vectors, strict=True):
            payload = {
                **chunk.metadata,
                "content": chunk.page_content,
            }
            points.append(
                PointStruct(
                    id=point_id_for(chunk.metadata["chunk_id"]),
                    vector=vector,
                    payload=payload,
                )
            )

        for start in range(0, len(points), UPSERT_BATCH_SIZE):
            client.upsert(
                collection_name=collection_name,
                points=points[start : start + UPSERT_BATCH_SIZE],
                wait=True,
            )

        point_count = client.count(
            collection_name=collection_name,
            exact=True,
        ).count

        if point_count != len(chunks):
            raise RuntimeError(
                f"Point 数量异常：期望 {len(chunks)}，实际 {point_count}"
            )
        indexed_at = datetime.now(UTC)

        manifest = {
            "schema_version": 1,
            "build_id": build_id,
            "started_at": started_at.isoformat(),
            "indexed_at": indexed_at.isoformat(),
            "collection_name": collection_name,
            "embedding_model": require_env("EMBEDDING_MODEL"),
            "vector_size": vector_size,
            "distance": "cosine",
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "point_count": point_count,
            "document_hashes": {
                document.metadata["doc_id"]: document.metadata["content_sha256"]
                for document in documents
            },
        }
        MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
        manifest_path = MANIFEST_DIR / f"{build_id}.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("collection:", collection_name)
        print("indexed points:", point_count)
        print("vector size:", vector_size)

        # 查询侧必须使用同一个 Embedding 模型。
        question = "故宫博物院成立于哪一天？"
        query_vector = embedding_model.embed_query(question)

        query_filter = Filter(
            must=[
                FieldCondition(
                    key="attraction",
                    match=MatchValue(value="forbidden_city"),
                )
            ]
        )

        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=TOP_K,
            with_payload=True,
            with_vectors=False,
        )
        for rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            preview = payload.get("content", "")
            preview = preview[:120].replace("\n", " ")

            print(
                f"{rank}. score={point.score:.4f} "
                f"doc_id={payload.get('doc_id')} "
                f"section={payload.get('h2')}"
            )
            print("   ", preview)

    finally:
        client.close()


if __name__ == "__main__":
    main()
