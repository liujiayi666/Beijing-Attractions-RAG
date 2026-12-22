from __future__ import annotations

import unittest

from langchain_core.messages import AIMessage

from rag.retrieval.chat_query_planner import ChatQueryPlanner
from rag.retrieval.query_rewrite import (
    MultiQueryRetriever,
    QueryPlanningError,
)
from rag.retrieval.retriever import RetrievedChunk


def make_chunk(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        score=1.0,
        payload={
            "chunk_id": chunk_id,
            "content": f"content-{chunk_id}",
        },
    )


class FakeChatModel:
    def __init__(self, content: str) -> None:
        self.content = content
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(content=self.content)


class StaticPlanner:
    def __init__(self, queries: tuple[str, ...]) -> None:
        self.queries = queries

    def plan(self, question: str) -> tuple[str, ...]:
        return self.queries


class FailingPlanner:
    def plan(self, question: str) -> tuple[str, ...]:
        raise QueryPlanningError("测试失败")


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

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
            make_chunk(f"{question}-1"),
            make_chunk(f"{question}-2"),
        ]

    def close(self) -> None:
        pass


class ChatQueryPlannerTests(unittest.TestCase):
    def test_parses_and_deduplicates_model_queries(self) -> None:
        model = FakeChatModel(
            '{"queries": ['
            '"故宫的主要功能是什么？", '
            '"天坛的主要功能是什么？", '
            '"故宫的主要功能是什么？"'
            "]}"
        )
        planner = ChatQueryPlanner(model)

        queries = planner.plan("故宫和天坛都与明清皇室有关，它们的主要功能有什么区别？")

        self.assertEqual(
            queries,
            (
                "故宫的主要功能是什么？",
                "天坛的主要功能是什么？",
            ),
        )
        self.assertEqual(len(model.messages), 2)

    def test_accepts_empty_query_plan(self) -> None:
        planner = ChatQueryPlanner(FakeChatModel('{"queries": []}'))

        self.assertEqual(planner.plan("故宫博物院成立于哪一天？"), ())

    def test_rejects_invalid_json(self) -> None:
        planner = ChatQueryPlanner(FakeChatModel("不是 JSON"))

        with self.assertRaisesRegex(QueryPlanningError, "JSON"):
            planner.plan("测试问题")


class MultiQueryRetrieverTests(unittest.TestCase):
    def test_keeps_original_deduplicates_and_forwards_filters(self) -> None:
        base = FakeRetriever()
        planner = StaticPlanner(
            (
                "故宫的主要功能是什么？",
                "原问题",
                "天坛的主要功能是什么？",
                "",
            )
        )
        retriever = MultiQueryRetriever(
            base,
            planner,
            per_query_k=3,
            max_rewrites=4,
            default_top_k=2,
        )

        hits = retriever.retrieve(
            "原问题",
            attraction="forbidden_city",
            category="history",
        )

        self.assertEqual(
            [call["question"] for call in base.calls],
            ["原问题", "故宫的主要功能是什么？", "天坛的主要功能是什么？"],
        )
        self.assertTrue(all(call["top_k"] == 3 for call in base.calls))
        self.assertTrue(
            all(call["attraction"] == "forbidden_city" for call in base.calls)
        )
        self.assertTrue(all(call["category"] == "history" for call in base.calls))
        self.assertEqual(len(hits), 2)
        self.assertEqual(len({hit.payload["chunk_id"] for hit in hits}), 2)
        trace = retriever.last_query_trace
        self.assertIsNotNone(trace)
        assert trace is not None
        self.assertEqual(
            trace.queries,
            ("原问题", "故宫的主要功能是什么？", "天坛的主要功能是什么？"),
        )
        self.assertEqual(
            [item.query for item in trace.subquery_results],
            ["原问题", "故宫的主要功能是什么？", "天坛的主要功能是什么？"],
        )
        self.assertFalse(trace.fallback_used)
        self.assertEqual(
            [hit.payload["chunk_id"] for hit in trace.fused_results],
            [hit.payload["chunk_id"] for hit in hits],
        )

    def test_planner_failure_falls_back_to_original_question(self) -> None:
        base = FakeRetriever()
        retriever = MultiQueryRetriever(base, FailingPlanner())

        hits = retriever.retrieve("原问题")

        self.assertEqual(len(base.calls), 1)
        self.assertEqual(base.calls[0]["question"], "原问题")
        self.assertEqual(
            [hit.payload["chunk_id"] for hit in hits],
            ["原问题-1", "原问题-2"],
        )
        trace = retriever.last_query_trace
        self.assertIsNotNone(trace)
        assert trace is not None
        self.assertTrue(trace.fallback_used)


if __name__ == "__main__":
    unittest.main()
