from __future__ import annotations

from typing import Self

from rag.config import RagSettings
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.qdrant_store import scroll_all_payloads
from rag.retrieval.retriever import QdrantRetriever, RetrievedChunk


class HybridRetriever:
    def __init__(
        self,
        settings: RagSettings,
        *,
        candidate_k: int = 20,
        rank_constant: int = 60,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k 必须大于 0")
        if rank_constant <= 0:
            raise ValueError("rank_constant 必须大于 0")
        self.settings = settings
        self._candidate_k = candidate_k
        self._rank_constant = rank_constant

        # QdrantRetriever 默认拥有并管理这个客户端。BM25 建在 Qdrant 的同一份快照上
        self._dense = QdrantRetriever(settings)

        try:
            payloads = scroll_all_payloads(
                self._dense.client, collection_name=self._dense.collection_name
            )

            self._bm25 = BM25Retriever(
                payloads,
                default_top_k=candidate_k,
            )
        except Exception:
            # BM25 构建失败时，不能遗留已经打开的 Qdrant 客户端。
            self._dense.close()
            raise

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

        candidate_limit = max(self._candidate_k, limit)

        dense_results = self._dense.retrieve(
            question,
            top_k=candidate_limit,
            attraction=attraction,
            category=category,
        )

        bm25_results = self._bm25.retrieve(
            question,
            top_k=candidate_limit,
            attraction=attraction,
            category=category,
        )

        return reciprocal_rank_fusion(
            [dense_results, bm25_results],
            rank_constant=self._rank_constant,
            limit=limit,
        )

    def close(self) -> None:
        self._dense.close()
        self._bm25.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
