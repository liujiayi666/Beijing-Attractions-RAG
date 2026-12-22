from __future__ import annotations

from collections.abc import Sequence
from math import isfinite

import httpx

from rag.retrieval.reranking import RerankDecision, RerankingError
from rag.retrieval.retriever import RetrievedChunk




class HttpReranker:
    """通过 HTTP endpoint 调用重排服务"""

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        model: str,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key 不能为空")
        if not endpoint.strip():
            raise ValueError("endpoint 不能为空")
        if not model.strip():
            raise ValueError("model 不能为空")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须大于 0")

        self._api_key = api_key
        self._url = endpoint.strip()
        self._model = model
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def rerank(
        self,
        question: str,
        candidates: Sequence[RetrievedChunk],
        *,
        limit: int,
    ) -> list[RerankDecision]:
        if not question.strip():
            raise ValueError("问题不能为空")
        if limit <= 0:
            raise ValueError("limit 必须大于 0")
        if not candidates:
            return []
        if limit > len(candidates):
            raise ValueError("limit 不能大于候选数量")

        documents: list[str] = []

        for candidate in candidates:
            content = candidate.payload.get("content")

            if not isinstance(content, str) or not content.strip():
                raise RerankingError(
                    f"候选 {candidate.payload.get('chunk_id')} 缺少非空 content"
                )

            documents.append(content)

        try:
            response = self._client.post(
                self._url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                },
                json={
                    "model": self._model,
                    "query": question,
                    "documents": documents,
                    "top_n": limit,
                    "return_documents": False,
                },
            )
            response.raise_for_status()
            data = response.json()

        except httpx.HTTPStatusError as error:
            raise RerankingError(
                f"Rerank API 返回 HTTP {error.response.status_code}"
            ) from error
        except httpx.HTTPError as error:
            raise RerankingError(f"Rerank API 请求失败：{error}") from error
        except ValueError as error:
            raise RerankingError("Rerank API 返回了无效 JSON") from error

        if not isinstance(data, dict):
            raise RerankingError("Rerank API 响应根节点必须是对象")

        results = data.get("results")
        if not isinstance(results, list):
            raise RerankingError("Rerank API 响应缺少 results 列表")

        decisions: list[RerankDecision] = []

        for item in results:
            if not isinstance(item, dict):
                raise RerankingError("Rerank API 的 results 元素必须是对象")

            index = item.get("index")
            raw_score = item.get("relevance_score")
            if isinstance(raw_score, bool) or not isinstance(
                raw_score,
                (int, float, str),
            ):
                raise RerankingError("Rerank API 返回了无效 relevance_score")

            if isinstance(index, bool) or not isinstance(index, int):
                raise RerankingError("Rerank API 返回了无效 index")

            try:
                score = float(raw_score)
            except (TypeError, ValueError) as error:
                raise RerankingError("Rerank API 返回了无效 relevance_score") from error

            if not isfinite(score):
                raise RerankingError("relevance_score 必须是有限数值")

            decisions.append(
                RerankDecision(
                    index=index,
                    score=score,
                )
            )

        # 不依赖服务端一定按分数降序返回。
        decisions.sort(key=lambda decision: decision.score, reverse=True)
        return decisions[:limit]

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
