from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from rag.retrieval.bm25 import BM25RetrievalError, BM25Retriever
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.qdrant_store import QdrantStoreError, scroll_all_payloads
from rag.retrieval.retriever import RetrievedChunk


def make_chunk(
    chunk_id: str,
    *,
    score: float = 0.0,
    payload: dict[str, Any] | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        score=score,
        payload=payload
        or {
            "chunk_id": chunk_id,
            "content": f"content-{chunk_id}",
        },
    )


class BM25RetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.retriever = BM25Retriever(
            [
                {
                    "chunk_id": "history-1",
                    "doc_id": "history",
                    "content": "故宫博物院成立于1925年10月10日。",
                    "attraction": "forbidden_city",
                },
                {
                    "chunk_id": "summer-1",
                    "doc_id": "summer",
                    "content": "颐和园的前身是清漪园。",
                    "attraction": "summer_palace",
                },
                {
                    "chunk_id": "ticket-1",
                    "doc_id": "ticket",
                    "content": "天坛联票包含祈年殿、回音壁和圜丘坛。",
                    "attraction": "temple_of_heaven",
                    "category": "visiting",
                },
            ]
        )

    def test_returns_lexically_matching_chunk(self) -> None:
        hits = self.retriever.retrieve("清漪园", top_k=2)

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].payload["doc_id"], "summer")

    def test_applies_filters_before_top_k(self) -> None:
        hits = self.retriever.retrieve(
            "联票包含什么",
            top_k=2,
            attraction="temple_of_heaven",
            category="visiting",
        )
        wrong_attraction = self.retriever.retrieve(
            "联票包含什么",
            attraction="forbidden_city",
        )

        self.assertEqual(hits[0].payload["doc_id"], "ticket")
        self.assertEqual(wrong_attraction, [])

    def test_returns_empty_without_lexical_overlap(self) -> None:
        self.assertEqual(self.retriever.retrieve("火星"), [])

    def test_rejects_duplicate_chunk_ids(self) -> None:
        payload = {
            "chunk_id": "duplicate",
            "content": "故宫资料",
        }

        with self.assertRaises(BM25RetrievalError):
            BM25Retriever([payload, payload])


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_fuses_ranks_and_limit(self) -> None:
        dense = [
            make_chunk("A", score=0.91),
            make_chunk("B", score=0.72),
            make_chunk("C", score=0.65),
        ]
        bm25 = [
            make_chunk("C", score=18.5),
            make_chunk("A", score=11.2),
            make_chunk("D", score=4.3),
        ]

        fused = reciprocal_rank_fusion(
            [dense, bm25],
            rank_constant=60,
            limit=3,
        )

        self.assertEqual(
            [chunk.payload["chunk_id"] for chunk in fused],
            ["A", "C", "B"],
        )
        self.assertTrue(
            math.isclose(fused[0].score, 1 / 61 + 1 / 62)
        )

    def test_rejects_duplicate_chunk_in_one_ranked_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "重复"):
            reciprocal_rank_fusion([[make_chunk("A"), make_chunk("A")]])

    def test_rejects_inconsistent_payload_for_same_chunk(self) -> None:
        first = make_chunk("A")
        second = RetrievedChunk(
            score=0.0,
            payload={
                "chunk_id": "A",
                "content": "different-content",
            },
        )

        with self.assertRaisesRegex(ValueError, "payload"):
            reciprocal_rank_fusion([[first], [second]])


@dataclass
class FakeRecord:
    id: int
    payload: dict[str, Any] | None


class FakeQdrantClient:
    def __init__(self, pages: list[tuple[list[FakeRecord], Any]]) -> None:
        self.pages = pages
        self.calls: list[dict[str, Any]] = []

    def scroll(self, **kwargs: Any) -> tuple[list[FakeRecord], Any]:
        self.calls.append(kwargs)
        page_index = 0 if kwargs["offset"] is None else 1
        return self.pages[page_index]


class ScrollPayloadTests(unittest.TestCase):
    def test_reads_all_pages_without_vectors(self) -> None:
        client = FakeQdrantClient(
            [
                ([FakeRecord(1, {"content": "first"})], "next-page"),
                ([FakeRecord(2, {"content": "second"})], None),
            ]
        )

        payloads = scroll_all_payloads(
            client,  # type: ignore[arg-type]
            collection_name="test_collection",
            page_size=1,
        )

        self.assertEqual(
            payloads,
            [{"content": "first"}, {"content": "second"}],
        )
        self.assertEqual(
            [call["offset"] for call in client.calls],
            [None, "next-page"],
        )
        self.assertTrue(
            all(call["with_vectors"] is False for call in client.calls)
        )

    def test_rejects_missing_payload(self) -> None:
        client = FakeQdrantClient([([FakeRecord(1, None)], None)])

        with self.assertRaises(QdrantStoreError):
            scroll_all_payloads(
                client,  # type: ignore[arg-type]
                collection_name="test_collection",
            )


class FakeDenseRetriever:
    instances: list[FakeDenseRetriever] = []

    def __init__(self, settings: object) -> None:
        self.settings = settings
        self.client = object()
        self.collection_name = "test_collection"
        self.closed = False
        self.calls: list[dict[str, Any]] = []
        self.__class__.instances.append(self)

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
        return []

    def close(self) -> None:
        self.closed = True


class HybridRetrieverTests(unittest.TestCase):
    def test_uses_same_client_filters_and_candidate_depth(self) -> None:
        FakeDenseRetriever.instances.clear()
        payloads = [
            {
                "chunk_id": "summer-1",
                "content": "颐和园的前身是清漪园。",
                "attraction": "summer_palace",
                "category": "history",
            }
        ]

        with (
            patch(
                "rag.retrieval.hybrid.QdrantRetriever",
                FakeDenseRetriever,
            ),
            patch(
                "rag.retrieval.hybrid.scroll_all_payloads",
                return_value=payloads,
            ) as scroll,
        ):
            retriever = HybridRetriever(
                object(),  # type: ignore[arg-type]
                candidate_k=7,
            )
            hits = retriever.retrieve(
                "清漪园",
                top_k=2,
                attraction="summer_palace",
                category="history",
            )

            dense = FakeDenseRetriever.instances[0]
            scroll.assert_called_once_with(
                dense.client,
                collection_name=dense.collection_name,
            )
            self.assertEqual(
                dense.calls[0],
                {
                    "question": "清漪园",
                    "top_k": 7,
                    "attraction": "summer_palace",
                    "category": "history",
                },
            )
            self.assertEqual(hits[0].payload["chunk_id"], "summer-1")

            retriever.close()
            self.assertTrue(dense.closed)


if __name__ == "__main__":
    unittest.main()
