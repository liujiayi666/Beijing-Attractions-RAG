from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from langx_app.chain import create_rag_chain
from langx_app.config import LangxRagSettings
from langx_app.indexing import COLLECTION_NAME
from langx_app.prompting import create_prompt, format_documents
from langx_app.retrieval import open_vector_store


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


class ChainTests(unittest.TestCase):
    def test_format_documents_includes_evidence_metadata(self) -> None:
        documents = [
            Document(
                page_content="# 天坛概况\n\n天坛占地 273 公顷。",
                metadata={
                    "title": "天坛概况与历史沿革",
                    "h2": "从皇家祭坛到世界文化遗产",
                },
            )
        ]

        formatted = format_documents(documents)

        self.assertIn("[1]", formatted)
        self.assertIn("标题：天坛概况与历史沿革", formatted)
        self.assertIn("章节：从皇家祭坛到世界文化遗产", formatted)
        self.assertIn("天坛占地 273 公顷", formatted)

    def test_chain_uses_parallel_branches_prompt_and_parser(self) -> None:
        store = FakeVectorStore()
        captured_prompt: list[str] = []

        def fake_chat(prompt_value) -> AIMessage:
            messages = prompt_value.to_messages()
            captured_prompt.extend(str(message.content) for message in messages)
            return AIMessage(content="模拟回答")

        with (
            patch(
                "langx_app.chain.open_vector_store",
                return_value=store,
            ),
            patch(
                "langx_app.chain.create_chat_model",
                return_value=RunnableLambda(fake_chat),
            ),
        ):
            vector_store, chain = create_rag_chain(make_settings())
            answer = chain.invoke("天坛占地多少公顷？")

        self.assertIs(vector_store, store)
        self.assertEqual(store.search_kwargs, {"k": 5})
        self.assertEqual(store.questions, ["天坛占地多少公顷？"])
        self.assertEqual(answer, "模拟回答")
        self.assertEqual(len(captured_prompt), 2)
        self.assertIn("只能根据 <evidence>", captured_prompt[0])
        self.assertIn("[1]", captured_prompt[1])
        self.assertIn("天坛占地多少公顷？", captured_prompt[1])

    def test_chain_batch_preserves_result_count(self) -> None:
        store = FakeVectorStore()

        with (
            patch(
                "langx_app.chain.open_vector_store",
                return_value=store,
            ),
            patch(
                "langx_app.chain.create_chat_model",
                return_value=RunnableLambda(
                    lambda _: AIMessage(content="模拟回答")
                ),
            ),
        ):
            _, chain = create_rag_chain(make_settings())
            answers = chain.batch(
                [
                    "天坛占地多少公顷？",
                    "故宫博物院成立于哪一天？",
                ]
            )

        self.assertEqual(answers, ["模拟回答", "模拟回答"])
        self.assertEqual(
            set(store.questions),
            {"天坛占地多少公顷？", "故宫博物院成立于哪一天？"},
        )

    def test_prompt_declares_context_and_question_variables(self) -> None:
        prompt = create_prompt()

        self.assertEqual(set(prompt.input_variables), {"context", "question"})

    @patch("langx_app.retrieval.QdrantVectorStore.from_existing_collection")
    @patch("langx_app.retrieval.create_embeddings")
    def test_open_vector_store_attaches_to_existing_collection(
        self,
        create_embeddings_mock,
        from_existing_collection,
    ) -> None:
        settings = make_settings()

        store = open_vector_store(settings)

        create_embeddings_mock.assert_called_once_with(settings)
        from_existing_collection.assert_called_once_with(
            embedding=create_embeddings_mock.return_value,
            path=str(settings.qdrant_path),
            collection_name=COLLECTION_NAME,
        )
        self.assertIs(store, from_existing_collection.return_value)


if __name__ == "__main__":
    unittest.main()
