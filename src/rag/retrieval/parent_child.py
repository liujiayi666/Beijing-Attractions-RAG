from __future__ import annotations

from rag.retrieval.contracts import Retriever
from rag.retrieval.retriever import RetrievedChunk


class ParentChildError(RuntimeError):
    """Child 与 Parent 的映射不满足约束时抛出。"""


class ParentChildRetriever:
    def __init__(
        self,
        retriever: Retriever,
        *,
        child_k: int = 20,
        default_top_k: int = 5,
    ) -> None:
        if child_k <= 0:
            raise ValueError("child_k 必须大于 0")
        if default_top_k <= 0:
            raise ValueError("default_top_k 必须大于 0")

        self._retriever = retriever
        self._child_k = child_k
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

        child_limit = max(self._child_k, limit)

        children = self._retriever.retrieve(
            question,
            top_k=child_limit,
            attraction=attraction,
            category=category,
        )

        if not children:
            return []

        parent_payloads: dict[str, dict] = {}
        parent_scores: dict[str, float] = {}
        matched_child_ids: dict[str, list[str]] = {}

        for child in children:
            payload = dict(child.payload)
            parent_id = payload.get("parent_id")
            parent_content = payload.get("parent_content")
            child_id = payload.get("chunk_id")

            if not isinstance(child_id, str) or not child_id.strip():
                raise ParentChildError("Child 缺少有效 chunk_id")
            if not isinstance(parent_id, str) or not parent_id.strip():
                raise ParentChildError(
                    f"Child {child_id} 缺少有效 parent_id"
                )
            if not isinstance(parent_content, str) or not parent_content.strip():
                raise ParentChildError(
                    f"Child {child_id} 缺少有效 parent_content"
                )

            if parent_id in parent_payloads:
                existing_content = parent_payloads[parent_id]["content"]
                if existing_content != parent_content:
                    raise ParentChildError(
                        f"Parent {parent_id} 的正文不一致"
                    )
                parent_scores[parent_id] = max(
                    parent_scores[parent_id],
                    float(child.score),
                )
                matched_child_ids[parent_id].append(child_id)
                continue

            parent_payload = dict(payload)
            parent_payload["chunk_id"] = parent_id
            parent_payload["content"] = parent_content
            parent_payload.pop("part_index", None)
            parent_payload.pop("parent_content", None)

            parent_token_count = payload.get("parent_token_count")
            if isinstance(parent_token_count, int):
                parent_payload["token_count"] = parent_token_count

            parent_payloads[parent_id] = parent_payload
            parent_scores[parent_id] = float(child.score)
            matched_child_ids[parent_id] = [child_id]

        parents = [
            RetrievedChunk(
                score=parent_scores[parent_id],
                payload={
                    **parent_payload,
                    "matched_child_ids": matched_child_ids[parent_id],
                },
            )
            for parent_id, parent_payload in parent_payloads.items()
        ]

        parents.sort(
            key=lambda hit: (
                -hit.score,
                str(hit.payload["chunk_id"]),
            )
        )
        return parents[:limit]

    def close(self) -> None:
        self._retriever.close()

    @property
    def last_query_trace(self):
        return getattr(self._retriever, "last_query_trace", None)