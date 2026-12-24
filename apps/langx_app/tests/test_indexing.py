from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from langx_app.config import LangxRagSettings
from langx_app.indexing import (
    COLLECTION_NAME,
    build_vector_store,
    point_id_for_chunk,
    prepare_documents,
)


def make_settings(tmp_path: str) -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
        qdrant_path=f"{tmp_path}/qdrant",
    )


class IndexingTests(unittest.TestCase):
    def test_point_id_is_stable_uuid(self) -> None:
        first = point_id_for_chunk("chunk-a")
        second = point_id_for_chunk("chunk-a")
        other = point_id_for_chunk("chunk-b")

        self.assertEqual(first, second)
        self.assertNotEqual(first, other)

    def test_prepare_documents_preserves_content_and_metadata(self) -> None:
        source = Document(
            page_content="# 天坛\n\n天坛占地273公顷。",
            metadata={
                "chunk_id": "chunk-a",
                "doc_id": "temple-of-heaven-history",
                "title": "天坛概况",
            },
        )

        prepared = prepare_documents([source])

        self.assertEqual(len(prepared), 1)
        self.assertEqual(prepared[0].page_content, source.page_content)
        self.assertEqual(prepared[0].metadata, source.metadata)
        self.assertEqual(
            prepared[0].id,
            point_id_for_chunk("chunk-a"),
        )

    def test_prepare_documents_rejects_missing_chunk_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "chunk_id"):
            prepare_documents([Document(page_content="text", metadata={})])

    @patch("langx_app.indexing.QdrantVectorStore.from_documents")
    @patch("langx_app.indexing.create_embeddings")
    def test_build_vector_store_uses_official_qdrant_store(
        self,
        create_embeddings,
        from_documents,
    ) -> None:
        settings = make_settings("/tmp/langchain-app-test")
        documents = [
            Document(
                page_content="天坛占地273公顷。",
                metadata={"chunk_id": "chunk-a"},
            )
        ]

        store = build_vector_store(settings, documents)

        create_embeddings.assert_called_once_with(settings)
        from_documents.assert_called_once_with(
            documents=[
                Document(
                    id=point_id_for_chunk("chunk-a"),
                    page_content="天坛占地273公顷。",
                    metadata={"chunk_id": "chunk-a"},
                )
            ],
            embedding=create_embeddings.return_value,
            path="/tmp/langchain-app-test/qdrant",
            collection_name=COLLECTION_NAME,
        )
        self.assertIs(store, from_documents.return_value)


if __name__ == "__main__":
    unittest.main()
