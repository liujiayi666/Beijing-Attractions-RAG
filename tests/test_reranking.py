from __future__ import annotations

import json
import unittest

import httpx

from rag.retrieval.http_reranker import HttpReranker
from rag.retrieval.reranking import RerankDecision, RerankingError, RerankingRetriever
from rag.retrieval.retriever import RetrievedChunk


def make_chunk(chunk_id: str, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(
        score=score,
        payload={
            "chunk_id": chunk_id,
            "content": f"content-{chunk_id}",
        },
    )


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.closed = False

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        attraction: str | None = None,
        category: str | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {
                "question": question,
                "top_k": top_k,
                "attraction": attraction,
                "category": category,
            }
        )
        return [
            make_chunk("c1", 0.9),
            make_chunk("c2", 0.8),
            make_chunk("c3", 0.7),
            make_chunk("c4", 0.6),
        ]

    def close(self) -> None:
        self.closed = True


class ReverseReranker:
    def __init__(self, decisions: list[RerankDecision] | None = None) -> None:
        self.decisions = decisions
        self.calls = []
        self.closed = False

    def rerank(self, question, candidates, *, limit):
        self.calls.append(
            {
                "question": question,
                "candidate_count": len(candidates),
                "limit": limit,
            }
        )
        if self.decisions is not None:
            return self.decisions
        return [
            RerankDecision(index=index, score=float(index))
            for index in range(limit - 1, -1, -1)
        ]

    def close(self) -> None:
        self.closed = True


class RerankingRetrieverTests(unittest.TestCase):
    def test_fetches_candidates_and_returns_only_requested_limit(self) -> None:
        base = FakeRetriever()
        reranker = ReverseReranker()
        retriever = RerankingRetriever(
            base,
            reranker,
            candidate_k=4,
            default_top_k=2,
        )

        hits = retriever.retrieve(
            "测试问题",
            attraction="forbidden_city",
            category="history",
        )

        self.assertEqual(
            base.calls,
            [
                {
                    "question": "测试问题",
                    "top_k": 4,
                    "attraction": "forbidden_city",
                    "category": "history",
                }
            ],
        )
        self.assertEqual(
            [hit.payload["chunk_id"] for hit in hits],
            ["c2", "c1"],
        )
        self.assertEqual([hit.score for hit in hits], [1.0, 0.0])

        retriever.close()
        self.assertTrue(base.closed)
        self.assertTrue(reranker.closed)

    def test_rejects_duplicate_candidate_index(self) -> None:
        reranker = ReverseReranker(
            decisions=[
                RerankDecision(index=1, score=0.9),
                RerankDecision(index=1, score=0.8),
            ]
        )
        retriever = RerankingRetriever(FakeRetriever(), reranker)

        with self.assertRaisesRegex(RerankingError, "重复"):
            retriever.rerank_candidates(
                "测试问题",
                [make_chunk("c1"), make_chunk("c2")],
                limit=2,
            )

    def test_rejects_out_of_range_candidate_index(self) -> None:
        reranker = ReverseReranker(
            decisions=[RerankDecision(index=3, score=0.9)]
        )
        retriever = RerankingRetriever(FakeRetriever(), reranker)

        with self.assertRaisesRegex(RerankingError, "无效"):
            retriever.rerank_candidates(
                "测试问题",
                [make_chunk("c1"), make_chunk("c2")],
                limit=1,
            )


class HttpRerankerTests(unittest.TestCase):
    def test_uses_exact_endpoint_and_parses_scores(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            self.assertEqual(
                str(request.url),
                "https://rerank.example.test/custom",
            )
            self.assertEqual(payload["model"], "test-reranker")
            self.assertEqual(payload["query"], "测试问题")
            self.assertEqual(payload["documents"], ["content-a", "content-b"])
            self.assertEqual(payload["top_n"], 2)
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 1, "relevance_score": 0.25},
                        {"index": 0, "relevance_score": 0.75},
                    ]
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        reranker = HttpReranker(
            api_key="test-key",
            endpoint="https://rerank.example.test/custom",
            model="test-reranker",
            client=client,
        )

        decisions = reranker.rerank(
            "测试问题",
            [
                RetrievedChunk(
                    score=0.1,
                    payload={"chunk_id": "a", "content": "content-a"},
                ),
                RetrievedChunk(
                    score=0.2,
                    payload={"chunk_id": "b", "content": "content-b"},
                ),
            ],
            limit=2,
        )

        self.assertEqual(
            decisions,
            [
                RerankDecision(index=0, score=0.75),
                RerankDecision(index=1, score=0.25),
            ],
        )
        client.close()


if __name__ == "__main__":
    unittest.main()
