from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from rag.retrieval.retriever import RetrievedChunk


class RerankingError(RuntimeError):
    """重排器返回了不满足约束的结果时抛出。"""


@dataclass(frozen=True)
class RerankDecision:
    index: int
    score: float


class Reranker(Protocol):
    """只负责对给定候选重新打分和排序。"""

    def rerank(
        self,
        question: str,
        candidates: Sequence[RetrievedChunk],
        *,
        limit: int,
    ) -> list[RerankDecision]: ...

    def close(self) -> None: ...


class CandidateRetriever(Protocol):
    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        attraction: str | None = None,
        category: str | None = None,
    ) -> list[RetrievedChunk]: ...

    def close(self) -> None: ...


class RerankingRetriever:
    def __init__(
        self,
        retriever: CandidateRetriever,
        reranker: Reranker,
        *,
        candidate_k: int = 20,
        default_top_k: int = 5,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k 必须大于 0")
        if default_top_k <= 0:
            raise ValueError("default_top_k 必须大于 0")

        self._retriever = retriever
        self._reranker = reranker
        self._candidate_k = candidate_k
        self._default_top_k = default_top_k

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

        limit = self._default_top_k if top_k is None else top_k
        if limit <= 0:
            raise ValueError("top_k 必须大于 0")

        candidate_limit = max(self._candidate_k, limit)

        candidates = self._retriever.retrieve(
            question,
            top_k=candidate_limit,
            attraction=attraction,
            category=category,
        )

        return self.rerank_candidates(
            question,
            candidates,
            limit=limit,
        )

    def rerank_candidates(
        self,
        question: str,
        candidates: Sequence[RetrievedChunk],
        *,
        limit: int,
    ) -> list[RetrievedChunk]:
        if not question.strip():
            raise ValueError("问题不能为空")
        if limit <= 0:
            raise ValueError("limit 必须大于 0")
        if not candidates:
            return []

        expected_count = min(limit, len(candidates))

        decisions = self._reranker.rerank(
            question,
            candidates,
            limit=expected_count,
        )

        if len(decisions) != expected_count:
            raise RerankingError(
                f"重排结果数量异常：期望 {expected_count}，实际 {len(decisions)}"
            )

        seen_indices: set[int] = set()
        reranked: list[RetrievedChunk] = []

        for decision in decisions:
            index = decision.index

            if index < 0 or index >= len(candidates):
                raise RerankingError(f"重排结果包含无效候选下标：{index}")

            if index in seen_indices:
                raise RerankingError(f"重排结果包含重复候选下标：{index}")

            seen_indices.add(index)
            candidate = candidates[index]

            reranked.append(
                RetrievedChunk(
                    score=float(decision.score),
                    payload=dict(candidate.payload),
                )
            )

        return reranked

    def close(self) -> None:
        try:
            self._retriever.close()
        finally:
            self._reranker.close()
