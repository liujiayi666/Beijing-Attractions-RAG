from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from langx_app.config import LangxRagSettings
from langx_app.graph import create_rag_graph


def make_settings() -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
        default_top_k=5,
    )


class FakeVectorStore:
    def __init__(self) -> None:
        self.search_kwargs = None
        self.questions: list[str] = []

    def as_retriever(self, *, search_kwargs):
        self.search_kwargs = search_kwargs

        def retrieve(question: str) -> list[Document]:
            self.questions.append(question)
            return [
                Document(
                    page_content="天坛占地 273 公顷。",
                    metadata={
                        "doc_id": "temple-of-heaven-history",
                        "title": "天坛概况与历史沿革",
                        "h2": "从皇家祭坛到世界文化遗产",
                    },
                )
            ]

        return RunnableLambda(retrieve)


class GraphTests(unittest.TestCase):
    def test_graph_retrieves_then_generates_with_shared_prompt(self) -> None:
        store = FakeVectorStore()
        captured_prompt: list[str] = []

        def fake_chat(prompt_value) -> AIMessage:
            messages = prompt_value.to_messages()
            captured_prompt.extend(str(message.content) for message in messages)
            return AIMessage(content="天坛占地 273 公顷 [1]。")

        with (
            patch(
                "langx_app.graph.open_vector_store",
                return_value=store,
            ),
            patch(
                "langx_app.graph.create_chat_model",
                return_value=RunnableLambda(fake_chat),
            ),
        ):
            vector_store, graph = create_rag_graph(make_settings())
            result = graph.invoke({"question": "天坛占地多少公顷？"})

        self.assertIs(vector_store, store)
        self.assertEqual(store.search_kwargs, {"k": 5})
        self.assertEqual(store.questions, ["天坛占地多少公顷？"])
        self.assertEqual(result["question"], "天坛占地多少公顷？")
        self.assertEqual(result["answer"], "天坛占地 273 公顷 [1]。")
        self.assertEqual(len(captured_prompt), 2)
        self.assertIn("只能根据 <evidence>", captured_prompt[0])
        self.assertIn("[1]", captured_prompt[1])
        self.assertIn("天坛占地多少公顷？", captured_prompt[1])


if __name__ == "__main__":
    unittest.main()
