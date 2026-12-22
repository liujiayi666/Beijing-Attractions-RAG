from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import jieba
from rank_bm25 import BM25Okapi

from rag.retrieval.retriever import RetrievedChunk


class BM25RetrievalError(RuntimeError):
    """BM25 索引输入不满足约束时抛出。"""


def tokenize_zh_en(text: str) -> list[str]:
    """用 jieba 搜索模式切词，并统一大小写、过滤标点。"""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [
        token
        for token in jieba.lcut_for_search(normalized)
        if any(char.isalnum() for char in token)
    ]


def _matches_filters(
    payload: Mapping[str, Any],
    *,
    attraction: str | None,
    category: str | None,
) -> bool:
    conditions = {
        "attraction": attraction,
        "category": category,
    }
    return all(
        expected is None or payload.get(key) == expected
        for key, expected in conditions.items()
    )


class BM25Retriever:
    def __init__(
        self,
        payloads: Sequence[Mapping[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        default_top_k: int = 5,
    ) -> None:
        if not payloads:
            raise BM25RetrievalError("没有可建立 BM25 索引的 Chunk")
        if k1 <= 0:
            raise ValueError("k1 必须大于 0")
        if not 0 <= b <= 1:
            raise ValueError("b 必须在 0 到 1 之间")
        if default_top_k <= 0:
            raise ValueError("default_top_k 必须大于 0")

        stored_payloads: list[dict[str, Any]] = []
        tokenized_docs: list[list[str]] = []
        token_sets: list[frozenset[str]] = []
        seen_chunk_ids: set[str] = set()

        for raw_payload in payloads:
            payload = dict(raw_payload)
            chunk_id = payload.get("chunk_id")

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise BM25RetrievalError("Chunk 缺少稳定的 chunk_id")
            if chunk_id in seen_chunk_ids:
                raise BM25RetrievalError(f"chunk_id 重复：{chunk_id}")

            content = payload.get("content")
            if not isinstance(content, str) or not content.strip():
                raise BM25RetrievalError(f"Chunk 缺少非空 content：{chunk_id}")

            tokens = tokenize_zh_en(content)
            if not tokens:
                raise BM25RetrievalError(f"Chunk 没有产生有效词项：{chunk_id}")

            seen_chunk_ids.add(chunk_id)
            stored_payloads.append(payload)
            tokenized_docs.append(tokens)
            token_sets.append(frozenset(tokens))

        # BM25 库负责统计 TF、IDF、文档长度并计算得分。
        self._bm25 = BM25Okapi(
            tokenized_docs,
            k1=k1,
            b=b,
        )
        self._payloads = tuple(stored_payloads)
        self._token_sets = tuple(token_sets)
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

        query_terms = sorted(set(tokenize_zh_en(question)))
        if not query_terms:
            return []

        scores = self._bm25.get_scores(query_terms)
        query_term_set = set(query_terms)
        candidates: list[RetrievedChunk] = []

        for index, payload in enumerate(self._payloads):
            if not _matches_filters(
                payload,
                attraction=attraction,
                category=category,
            ):
                continue

            # 分数正负不代表有无词项匹配。
            if query_term_set.isdisjoint(self._token_sets[index]): #集合没交集就退出本次循环
                continue

            candidates.append(
                RetrievedChunk(
                    score=float(scores[index]),
                    payload=payload,
                )
            )

        candidates.sort(
            key=lambda chunk: (
                -chunk.score,
                str(chunk.payload.get("chunk_id", "")),
            )
        )
        return candidates[:limit]

    def close(self) -> None:
        """与 QdrantRetriever 的接口保持一致；内存索引无需关闭。"""
