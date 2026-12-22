from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from rag.retrieval.contracts import Retriever
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.retriever import RetrievedChunk


class QueryPlanningError(RuntimeError):
    """Query Planner 返回了不满足约束的查询计划时抛出。"""


class QueryPlanner(Protocol):
    def plan(self, question: str) -> Sequence[str]: ...


@dataclass(frozen=True)
class SubQueryResults:
    query: str
    results: tuple[RetrievedChunk, ...]


@dataclass(frozen=True)
class QueryTrace:
    original_question: str
    queries: tuple[str, ...]
    subquery_results: tuple[SubQueryResults, ...]
    fused_results: tuple[RetrievedChunk, ...]
    fallback_used: bool


class MultiQueryRetriever:
    def __init__(
        self,
        retriever: Retriever,
        planner: QueryPlanner,
        *,
        per_query_k: int = 5,
        max_rewrites: int = 2,
        rank_constant: int = 60,
        default_top_k: int = 5,
    ) -> None:
        if per_query_k <= 0:
            raise ValueError("per_query_k 必须大于 0")
        if max_rewrites < 0:
            raise ValueError("max_rewrites 不能小于 0")
        if rank_constant <= 0:
            raise ValueError("rank_constant 必须大于 0")
        if default_top_k <= 0:
            raise ValueError("default_top_k 必须大于 0")

        self._retriever = retriever
        self._planner = planner
        self._per_query_k = per_query_k #每个子查询各召回多少数据
        self._max_rewrites = max_rewrites
        self._rank_constant = rank_constant
        self._default_top_k = default_top_k
        self._last_query_trace: QueryTrace | None = None

    @property
    def last_query_trace(self) -> QueryTrace | None:
        return self._last_query_trace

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

        self._last_query_trace = None
        fallback_used = False

        try:
            planned = self._planner.plan(question)
        except QueryPlanningError:
            # 改写失败不能阻断回答，退回只检索原始问题。
            planned = ()
            fallback_used = True

        if len(planned) > self._max_rewrites:
            raise QueryPlanningError(
                f"改写查询数量过多：最多 {self._max_rewrites} 条，"
                f"实际 {len(planned)} 条"
            )

        # 原始问题永远保留，并去掉空字符串与重复查询。
        ordered_queries: dict[str, None] = {}

        for query in (question, *planned):
            normalized = query.strip()
            if normalized:
                ordered_queries[normalized] = None

        queries = list(ordered_queries) #删除重复文本，避免同一结果被 RRF 重复加分
        per_query_limit = max(self._per_query_k, limit)

        if len(queries) == 1:
            results = self._retriever.retrieve(
                queries[0],
                top_k=per_query_limit,
                attraction=attraction,
                category=category,
            )
            final_results = results[:limit]
            self._last_query_trace = QueryTrace(
                original_question=question,
                queries=tuple(queries),
                subquery_results=(
                    SubQueryResults(
                        query=queries[0],
                        results=tuple(results),
                    ),
                ),
                fused_results=tuple(final_results),
                fallback_used=fallback_used,
            )
            return final_results

        subquery_results: list[SubQueryResults] = []

        for query in queries:
            results = self._retriever.retrieve(
                query,
                top_k=per_query_limit,
                attraction=attraction,
                category=category,
            )
            subquery_results.append(
                SubQueryResults(
                    query=query,
                    results=tuple(results),
                )
            )

        fused_results = reciprocal_rank_fusion(
            [item.results for item in subquery_results],
            rank_constant=self._rank_constant,
            limit=limit,
        )
        self._last_query_trace = QueryTrace(
            original_question=question,
            queries=tuple(queries),
            subquery_results=tuple(subquery_results),
            fused_results=tuple(fused_results),
            fallback_used=fallback_used,
        )
        return fused_results

    def close(self) -> None:
        self._retriever.close()
