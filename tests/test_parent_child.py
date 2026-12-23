from __future__ import annotations

import unittest
from typing import Any

from rag.retrieval.parent_child import ParentChildError, ParentChildRetriever
from rag.retrieval.retriever import RetrievedChunk


def make_child(
    child_id: str,
    *,
    parent_id: str = "parent-1",
    score: float = 0.5,
    parent_content: str = "完整 Parent 正文",
) -> RetrievedChunk:
    return RetrievedChunk(
        score=score,
        payload={
            "chunk_id": child_id,
            "parent_id": parent_id,
            "parent_content": parent_content,
            "parent_token_count": 120,
            "content": f"Child {child_id} 正文",
            "part_index": 0,
            "token_count": 30,
            "doc_id": "test-doc",
            "title": "测试文档",
            "section": "测试章节",
        },
    )


class FakeRetriever:
    def __init__(self, children: list[RetrievedChunk]) -> None:
        self.children = children
        self.calls: list[dict[str, Any]] = []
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
        return self.children

    def close(self) -> None:
        self.closed = True


class ParentChildRetrieverTests(unittest.TestCase):
    def test_collapses_children_and_uses_best_score_and_parent_content(self) -> None:
        base = FakeRetriever(
            [
                make_child(
                    "child-a1",
                    parent_id="parent-a",
                    score=0.4,
                    parent_content="完整 Parent A",
                ),
                make_child(
                    "child-b1",
                    parent_id="parent-b",
                    score=0.8,
                    parent_content="完整 Parent B",
                ),
                make_child(
                    "child-a2",
                    parent_id="parent-a",
                    score=0.95,
                    parent_content="完整 Parent A",
                ),
            ]
        )
        retriever = ParentChildRetriever(
            base,
            child_k=7,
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
                    "top_k": 7,
                    "attraction": "forbidden_city",
                    "category": "history",
                }
            ],
        )
        self.assertEqual(
            [hit.payload["chunk_id"] for hit in hits],
            ["parent-a", "parent-b"],
        )
        self.assertEqual([hit.score for hit in hits], [0.95, 0.8])
        self.assertEqual(hits[0].payload["content"], "完整 Parent A")
        self.assertEqual(
            hits[0].payload["matched_child_ids"],
            ["child-a1", "child-a2"],
        )
        self.assertEqual(hits[0].payload["token_count"], 120)
        self.assertNotIn("part_index", hits[0].payload)
        self.assertNotIn("parent_content", hits[0].payload)

        retriever.close()
        self.assertTrue(base.closed)

    def test_rejects_inconsistent_parent_content(self) -> None:
        retriever = ParentChildRetriever(
            FakeRetriever(
                [
                    make_child(
                        "child-a1",
                        parent_id="parent-a",
                        parent_content="版本一",
                    ),
                    make_child(
                        "child-a2",
                        parent_id="parent-a",
                        parent_content="版本二",
                    ),
                ]
            )
        )

        with self.assertRaisesRegex(ParentChildError, "正文不一致"):
            retriever.retrieve("测试问题")

    def test_rejects_missing_parent_fields(self) -> None:
        for field in ("parent_id", "parent_content"):
            with self.subTest(field=field):
                child = make_child("child-a1")
                payload = dict(child.payload)
                payload[field] = ""
                retriever = ParentChildRetriever(
                    FakeRetriever(
                        [
                            RetrievedChunk(
                                score=child.score,
                                payload=payload,
                            )
                        ]
                    )
                )

                with self.assertRaisesRegex(ParentChildError, field):
                    retriever.retrieve("测试问题")

    def test_forwards_nested_query_trace(self) -> None:
        trace = object()
        base = FakeRetriever([])
        base.last_query_trace = trace  # type: ignore[attr-defined]
        retriever = ParentChildRetriever(base)

        self.assertIs(retriever.last_query_trace, trace)


if __name__ == "__main__":
    unittest.main()
