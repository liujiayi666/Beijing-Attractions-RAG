from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Condition, FieldCondition, Filter, MatchValue

from rag.config import RagSettings
from rag.embeddings import EmbeddingModel, create_embedding_model


class RetrievalError(RuntimeError):
    """检索索引或查询输入不满足约束时抛出。"""


@dataclass(frozen=True)
class RetrievedChunk:
    score: float
    payload: dict[str, Any]


def load_latest_manifest(
    manifest_dir: str | Path,
    *,
    embedding_model: str | None = None,
) -> dict[str, Any]:
    """选择最新的成功构建，并可按 Embedding 模型筛选。"""
    directory = Path(manifest_dir)
    if not directory.is_dir():
        raise RetrievalError(f"Manifest 目录不存在：{directory}")
    candidates: list[dict[str, Any]] = []  # 候选
    for path in directory.glob("*.json"):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RetrievalError(f"无法读取 Manifest：{path}") from error
        if not isinstance(manifest, dict):
            raise RetrievalError(f"Manifest 根节点必须是映射：{path}")

        if manifest.get("status", "succeeded") != "succeeded":
            continue

        if (
            embedding_model is not None
            and manifest.get("embedding_model") != embedding_model
        ):
            continue
        candidates.append(manifest)

    if not candidates:
        raise RetrievalError("没有找到符合条件的成功 Build Manifest")

    return max(
        candidates,
        key=lambda manifest: str(
            manifest.get("indexed_at") or manifest.get("started_at") or ""
        ),
    )


def build_query_filter(
    *,
    attraction: str | None = None,
    category: str | None = None,
) -> Filter | None:
    """构造景点、类别等字段的可选 Metadata Filter。"""
    conditions: list[Condition] = []

    for key, value in (
        ("attraction", attraction),
        ("category", category),
    ):
        if value is not None:
            conditions.append(
                FieldCondition(
                    key=key,
                    match=MatchValue(value=value),
                )
            )

    return Filter(must=conditions) if conditions else None


class QdrantRetriever:
    def __init__(
        self,
        settings: RagSettings,
        *,
        embedding_model: EmbeddingModel | None = None,
        client: QdrantClient | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self.manifest = manifest or load_latest_manifest(
            settings.manifest_dir,
            embedding_model=settings.embedding_model,
        )
        manifest_model = self.manifest.get("embedding_model")

        if manifest_model != settings.embedding_model:
            raise RetrievalError(
                "当前 Embedding 模型与 Manifest 不一致："
                f"{settings.embedding_model!r} != {manifest_model!r}"
            )

        self.collection_name = str(self.manifest["collection_name"])
        self.vector_size = int(self.manifest["vector_size"])
        expected_points = int(self.manifest["point_count"])
        self.embedding_model = embedding_model or create_embedding_model(settings)

        self._owns_client = client is None

        if client is not None:
            self.client = client
        else:
            if not settings.qdrant_path.is_dir():
                raise RetrievalError(f"Qdrant 数据目录不存在：{settings.qdrant_path}")

            self.client = QdrantClient(path=str(settings.qdrant_path))

        try:
            info = self.client.get_collection(self.collection_name)
        except Exception as error:
            self.close()
            raise RetrievalError(
                f"无法读取 Collection：{self.collection_name}"
            ) from error

        if info.points_count != expected_points:
            self.close()
            raise RetrievalError(
                "Collection Point 数量与 Manifest 不一致："
                f"{info.points_count} != {expected_points}"
            )

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        attraction: str | None = None,
        category: str | None = None,
    ) -> list[RetrievedChunk]:
        if not question.strip():
            raise ValueError("问题不能为空")

        limit = self.settings.default_top_k if top_k is None else top_k
        if limit <= 0:
            raise ValueError("top_k 必须大于 0")

        query_vector = self.embedding_model.embed_query(question)

        if len(query_vector) != self.vector_size:
            raise RetrievalError(
                f"查询向量维度错误：{len(query_vector)} != {self.vector_size}"
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=build_query_filter(
                attraction=attraction,
                category=category,
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        return [
            RetrievedChunk(
                score=float(point.score),
                payload=dict(point.payload or {}),
            )
            for point in response.points
        ]

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> QdrantRetriever:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# 选择成功的 Build Manifest
#     ↓
# 校验 Embedding 模型、向量维度和 Point 数量
#     ↓
# 问题 → embed_query()
#     ↓
# 构造可选 Metadata Filter
#     ↓
# Qdrant query_points()
#     ↓
# 返回 RetrievedChunk
