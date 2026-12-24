from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from langx_app.config import LangxRagSettings
from langx_app.ingestion import IngestionError, load_documents


def make_settings() -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
    )


class IngestionTests(unittest.TestCase):
    def test_loads_repository_catalog_into_langchain_chunks(self) -> None:
        documents = load_documents(make_settings())

        self.assertEqual(len({doc.metadata["doc_id"] for doc in documents}), 12)
        self.assertEqual(len(documents), 48)
        self.assertEqual(
            len({doc.metadata["chunk_id"] for doc in documents}),
            len(documents),
        )
        self.assertEqual(
            len({doc.id for doc in documents}),
            len(documents),
        )
        self.assertTrue(
            all(doc.metadata["token_count"] <= 300 for doc in documents)
        )

        forbidden_history_chunks = [
            doc
            for doc in documents
            if doc.metadata["doc_id"] == "forbidden-city-history"
        ]

        self.assertTrue(forbidden_history_chunks)
        self.assertTrue(
            all(
                doc.metadata["attraction"] == "forbidden_city"
                and doc.metadata["category"] == "history"
                and doc.metadata["h1"]
                and doc.metadata["h2"]
                for doc in forbidden_history_chunks
            )
        )
        self.assertTrue(
            any(
                doc.page_content.startswith(f"# {doc.metadata['h1']}")
                for doc in forbidden_history_chunks
            )
        )
        self.assertTrue(
            any(
                doc.page_content.startswith(f"## {doc.metadata['h2']}")
                for doc in forbidden_history_chunks
            )
        )

    def test_chunk_ids_are_stable(self) -> None:
        first = load_documents(make_settings())
        second = load_documents(make_settings())

        self.assertEqual(
            [doc.id for doc in first],
            [doc.id for doc in second],
        )
        self.assertEqual(
            [doc.metadata["chunk_id"] for doc in first],
            [doc.metadata["chunk_id"] for doc in second],
        )

    def test_rejects_unsupported_media_type(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            repository_root = Path(temporary_directory)
            (repository_root / "catalog").mkdir()
            (repository_root / "raw").mkdir()
            (repository_root / "raw" / "notes.txt").write_text(
                "测试资料",
                encoding="utf-8",
            )
            (repository_root / "catalog" / "catalog.yaml").write_text(
                """schema_version: 1
documents:
  plain:
    title: 纯文本
    content_uri: raw/notes.txt
    media_type: text/plain
    source: https://example.test
""",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(IngestionError, "Markdown"):
                load_documents(
                    make_settings(),
                    repository_root=repository_root,
                )


if __name__ == "__main__":
    unittest.main()
