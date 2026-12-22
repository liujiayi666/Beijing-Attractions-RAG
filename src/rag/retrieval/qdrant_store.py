from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


class QdrantStoreError(RuntimeError):
    """Qdrant 存储输入不满足不变量时抛出。"""


def point_id_for_chunk(chunk_id: str) -> uuid.UUID:
    """将稳定的 SHA-256 chunk_id 映射为确定性 UUID。"""
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise QdrantStoreError("chunk_id 不能为空")

    return uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"beijing-attractions-rag:{chunk_id}",
    )


def scroll_all_payloads(
    client: QdrantClient, *, collection_name: str, page_size: int = 100
) -> list[dict[str, Any]]:
    if not collection_name.strip():
        raise QdrantStoreError("collection_name 不能为空")
    if page_size <= 0:
        raise ValueError("page_size 必须大于 0")

    payloads: list[dict[str, Any]] = []
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for record in records:
            if not isinstance(record.payload, dict):
                raise QdrantStoreError(f"Point 缺少有效 Payload：{record.id}")
            payloads.append(dict(record.payload))

        if next_offset is None:
            return payloads

        offset = next_offset


def create_vector_collection(
    client: QdrantClient,
    *,
    collection_name: str,
    vector_size: int,
) -> None:
    """创建使用 COSINE 距离的单向量 Collection。"""
    if not collection_name.strip():
        raise QdrantStoreError("collection_name 不能为空")
    if vector_size <= 0:
        raise QdrantStoreError("vector_size 必须大于 0")

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )


def build_points(
    chunks: Sequence[Document],
    vectors: Sequence[Sequence[float]],
) -> list[PointStruct]:
    """将 Chunk 和向量组合成待写入的 Qdrant Point。"""
    if not chunks:
        raise QdrantStoreError("没有可写入的 Chunk")
    if len(chunks) != len(vectors):
        raise QdrantStoreError("Chunk 数量与向量数量不一致")
    vector_size = len(vectors[0])
    if vector_size == 0:
        raise QdrantStoreError("向量不能为空")

    points: list[PointStruct] = []

    for chunk, vector in zip(chunks, vectors, strict=True):
        if len(vector) != vector_size:
            raise QdrantStoreError("向量维度不一致")
        chunk_id = chunk.metadata.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise QdrantStoreError("Chunk 缺少稳定的 chunk_id")

        payload = {**chunk.metadata, "content": chunk.page_content}

        points.append(
            PointStruct(
                id=point_id_for_chunk(chunk_id),
                vector=list(vector),
                payload=payload,
            )
        )

    return points


def upsert_points(
    client: QdrantClient,
    *,
    collection_name: str,
    points: Sequence[PointStruct],
    batch_size: int = 32,
) -> None:
    """分批写入并等待每个批次完成。"""
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")
    if not points:
        return
    for start in range(0, len(points), batch_size):
        client.upsert(
            collection_name=collection_name,
            points=list(points[start : start + batch_size]),
            wait=True,
        )


def exact_point_count(
    client: QdrantClient,
    *,
    collection_name: str,
) -> int:
    """返回 Collection 中经过精确校验的 Point 数量。"""

    result = client.count(
        collection_name=collection_name,
        exact=True,
    )
    return int(result.count)


def delete_collection_if_exists(
    client: QdrantClient,
    *,
    collection_name: str,
) -> None:
    """删除指定 Collection; 创建失败后的清理流程使用。"""
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
