from __future__ import annotations

from collections.abc import Sequence

from rag.retrieval.retriever import RetrievedChunk


# ranked_lists = [
#     dense_results,
#     bm25_results,
# ]
# rank_constant 是 RRF 中用于平滑排名得分的常数。
# 值越小，排名靠前的结果优势越明显；
# 值越大，不同排名之间的得分差距越小。
def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    rank_constant: int = 60,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    """按各路中的名次做 RRF 融合，不直接比较原始分数。"""
    if rank_constant <= 0:
        raise ValueError("rank_constant 必须大于 0")
    if limit is not None and limit <= 0:
        raise ValueError("limit 必须大于 0")

    fused_scores: dict[str, float] = {}
    payloads: dict[str, dict] = {}

    for list_index, ranked_list in enumerate(ranked_lists, start=1):
        seen_chunk_ids: set[str] = set()

        for rank, chunk in enumerate(ranked_list, start=1):
            chunk_id = chunk.payload.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError("RRF 候选缺少 chunk_id")
            if chunk_id in seen_chunk_ids:
                raise ValueError(f"第 {list_index} 路结果存在重复 chunk_id：{chunk_id}")

            seen_chunk_ids.add(chunk_id)

            if chunk_id not in payloads:
                payloads[chunk_id] = dict(chunk.payload)
            elif payloads[chunk_id] != chunk.payload:
                raise ValueError(
                    f"同一个 chunk_id 在不同检索路中的 payload 不一致：{chunk_id}"
                )
            # 1.0 /（ k + rank） 第一名得到 1/(k+1)，第二名得到 1/(k+2)
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (
                rank_constant + rank
            )
    fused = [
        RetrievedChunk(
            score=score,
            payload=payloads[chunk_id],
        )
        for chunk_id, score in fused_scores.items()
    ]

    fused.sort(
        key=lambda chunk: (
            -chunk.score,
            str(chunk.payload["chunk_id"]),
        )
    )

    return fused if limit is None else fused[:limit]
