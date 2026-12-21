from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from rag.config import RagSettings
from rag.embeddings import EmbeddingModel, create_embedding_model
from rag.ingestion.loader import load_knowledge_base
from rag.ingestion.splitter import ChunkingConfig, split_documents
from rag.retrieval.qdrant_store import (
    build_points,
    create_vector_collection,
    delete_collection_if_exists,
    exact_point_count,
    upsert_points,
)

logger = logging.getLogger(__name__)


class IndexBuildError(RuntimeError):
    """索引构建输入或结果不满足不变量时抛出。"""


@dataclass(frozen=True)
class BuildResult:
    build_id: str
    collection_name: str
    manifest_path: Path
    manifest: dict[str, Any]


def _embed_chunks(
    texts: list[str],
    embedding_model: EmbeddingModel,
    *,
    batch_size: int,
) -> tuple[list[list[float]], int]:
    if batch_size <= 0:
        raise ValueError("embed_batch_size 必须大于 0")

    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        returned = embedding_model.embed_documents(batch)

        if len(returned) != len(batch):
            raise IndexBuildError("Embedding 返回数量与输入批次不一致")

        vectors.extend(returned)

    if len(vectors) != len(texts):
        raise IndexBuildError("向量数量与 Chunk 数量不一致")
    if not vectors or not vectors[0]:
        raise IndexBuildError("Embedding 返回了空向量")

    vector_size = len(vectors[0])

    if any(len(vector) != vector_size for vector in vectors):
        raise IndexBuildError("Embedding 返回了不同维度的向量")

    return vectors, vector_size


def _write_manifest(
    path: Path,
    manifest: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def build_index(
    settings: RagSettings,
    *,
    embedding_model: EmbeddingModel | None = None,
    chunking_config: ChunkingConfig | None = None,
    token_counter: Callable[[str], int] | None = None,
    embed_batch_size: int = 8,
    upsert_batch_size: int = 32,
    client: QdrantClient | None = None,
    build_id: str | None = None,
) -> BuildResult:
    """构建新的版本化 Qdrant Collection，并生成成功 Manifest。"""
    started_at = datetime.now(UTC)
    config = chunking_config or ChunkingConfig()
    model = embedding_model or create_embedding_model(settings)
    documents = load_knowledge_base(settings.project_root)
    chunks = split_documents(
        documents,
        config=config,
        token_counter=token_counter,
    )
    if not chunks:
        raise IndexBuildError("没有产生可索引的 Chunk")

    vectors, vector_size = _embed_chunks(
        [chunk.page_content for chunk in chunks],
        model,
        batch_size=embed_batch_size,
    )

    build_id = build_id or (
        started_at.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    )
    collection_name = f"beijing_attractions_{build_id}"

    owns_client = client is None

    if client is None:
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(settings.qdrant_path))

    collection_created = False

    try:
        create_vector_collection(
            client,
            collection_name=collection_name,
            vector_size=vector_size,
        )
        collection_created = True
        points = build_points(chunks, vectors)
        upsert_points(
            client,
            collection_name=collection_name,
            points=points,
            batch_size=upsert_batch_size,
        )
        point_count = exact_point_count(
            client,
            collection_name=collection_name,
        )

        if point_count != len(chunks):
            raise IndexBuildError(
                f"Point 数量异常：期望 {len(chunks)}，实际 {point_count}"
            )

        indexed_at = datetime.now(UTC)
        manifest_path = settings.manifest_dir / f"{build_id}.json"
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "status": "succeeded",
            "build_id": build_id,
            "started_at": started_at.isoformat(),
            "indexed_at": indexed_at.isoformat(),
            "collection_name": collection_name,
            "embedding_model": settings.embedding_model,
            "vector_size": vector_size,
            "distance": "cosine",
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "point_count": point_count,
            "chunking": {
                "max_tokens": config.max_tokens,
                "overlap_tokens": config.overlap_tokens,
                "token_counter": config.encoding_name,
            },
            "document_hashes": {
                document.metadata["doc_id"]: document.metadata["content_sha256"]
                for document in documents
            },
        }
        _write_manifest(manifest_path, manifest)
        return BuildResult(
            build_id=build_id,
            collection_name=collection_name,
            manifest_path=manifest_path,
            manifest=manifest,
        )
    except Exception:
        if collection_created:
            try:
                delete_collection_if_exists(
                    client,
                    collection_name=collection_name,
                )
            except Exception:
                logger.exception(
                    "清理失败的索引 Collection 时出错：%s",
                    collection_name,
                )
        raise
    finally:
        if owns_client:
            client.close()
