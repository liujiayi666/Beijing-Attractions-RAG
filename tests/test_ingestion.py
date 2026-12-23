from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document

from rag.catalog import CatalogError, load_catalog
from rag.ingestion.loader import load_knowledge_base
from rag.ingestion.splitter import (
    ChunkingConfig,
    make_token_counter,
    split_documents,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKEN_COUNTER = make_token_counter("cl100k_base")


class IngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.documents = load_knowledge_base(PROJECT_ROOT)

    def test_catalog_loads_twelve_documents(self) -> None:
        catalog = load_catalog(
            PROJECT_ROOT / "catalog" / "catalog.yaml",
            project_root=PROJECT_ROOT,
        )

        self.assertEqual(catalog.schema_version, 1)
        self.assertEqual(len(catalog.entries), 12)
        self.assertEqual(len(self.documents), 12)
        self.assertEqual(
            {document.metadata["doc_id"] for document in self.documents},
            {entry.doc_id for entry in catalog.entries},
        )

    def test_documents_separate_content_from_catalog_metadata(self) -> None:
        first = self.documents[0]

        self.assertTrue(first.page_content.startswith("# "))
        self.assertNotIn("---", first.page_content[:20])
        self.assertEqual(first.metadata["doc_id"], "forbidden-city-history")
        self.assertEqual(first.metadata["media_type"], "text/markdown")
        self.assertEqual(first.metadata["last_verified_at"], "2026-12-18")
        self.assertEqual(len(first.metadata["content_sha256"]), 64)

    def test_markdown_chunks_respect_budget_and_inherit_metadata(self) -> None:
        chunks = split_documents(
            self.documents,
            token_counter=TOKEN_COUNTER,
        )

        self.assertEqual(len(chunks), 46)
        self.assertTrue(
            all(
                chunk.metadata["token_count"]
                == TOKEN_COUNTER(chunk.page_content)
                <= 300
                for chunk in chunks
            )
        )
        self.assertTrue(
            all(
                {
                    "doc_id",
                    "source",
                    "last_verified_at",
                    "content_sha256",
                    "h2",
                    "chunk_id",
                    "section_index",
                    "part_index",
                    "parent_id",
                    "parent_content",
                    "parent_token_count",
                }
                <= chunk.metadata.keys()
                for chunk in chunks
            )
        )
        self.assertTrue(
            all(
                chunk.page_content.startswith(f"# {chunk.metadata['title']}")
                for chunk in chunks
            )
        )
        self.assertEqual(
            len({chunk.metadata["chunk_id"] for chunk in chunks}),
            46,
        )

        parent_groups: dict[str, list[Document]] = {}
        parent_by_section: dict[tuple[str, int], str] = {}

        for chunk in chunks:
            parent_id = chunk.metadata["parent_id"]
            location = (
                chunk.metadata["doc_id"],
                chunk.metadata["section_index"],
            )
            self.assertEqual(
                parent_by_section.setdefault(location, parent_id),
                parent_id,
            )
            parent_groups.setdefault(parent_id, []).append(chunk)

        self.assertEqual(len(parent_groups), 44)
        self.assertEqual(
            sum(len(group) > 1 for group in parent_groups.values()),
            2,
        )

        for group in parent_groups.values():
            self.assertEqual(
                len({chunk.metadata["parent_content"] for chunk in group}),
                1,
            )
            self.assertTrue(
                all(
                    chunk.metadata["token_count"]
                    <= chunk.metadata["parent_token_count"]
                    for chunk in group
                )
            )

    def test_plain_text_uses_recursive_strategy_without_markdown_headings(self) -> None:
        long_text = "。".join(f"第 {index} 段景点资料" for index in range(120))
        document = Document(
            page_content=long_text,
            metadata={
                "doc_id": "plain-text-example",
                "title": "景点补充长文本",
                "media_type": "text/plain",
                "source": "https://example.com/notes",
                "content_sha256": "a" * 64,
            },
        )

        chunks = split_documents(
            [document],
            config=ChunkingConfig(max_tokens=80, overlap_tokens=10),
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(
                chunk.metadata["token_count"] <= 80
                and chunk.page_content.startswith("景点补充长文本\n\n")
                and "h2" not in chunk.metadata
                for chunk in chunks
            )
        )
        self.assertEqual(
            len({chunk.metadata["parent_id"] for chunk in chunks}),
            1,
        )
        self.assertEqual(
            len({chunk.metadata["parent_content"] for chunk in chunks}),
            1,
        )
        self.assertGreater(
            chunks[0].metadata["parent_token_count"],
            80,
        )

    def test_plain_text_enters_through_catalog_without_domain_filters(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            (project_root / "catalog").mkdir()
            (project_root / "raw").mkdir()
            (project_root / "raw" / "long-notes.txt").write_text(
                "这是一篇没有景点分类、没有 Markdown 标题的长文本资料。",
                encoding="utf-8",
            )
            (project_root / "catalog" / "catalog.yaml").write_text(
                """schema_version: 1
content_roots:
  - raw
taxonomy: {}
documents:
  generic-long-text:
    title: 通用长文本资料
    content_uri: raw/long-notes.txt
    media_type: text/plain
    source: https://example.com/long-notes
""",
                encoding="utf-8",
            )

            documents = load_knowledge_base(project_root)

        self.assertEqual(len(documents), 1)
        document = documents[0]
        self.assertEqual(document.metadata["doc_id"], "generic-long-text")
        self.assertEqual(document.metadata["media_type"], "text/plain")
        self.assertNotIn("attraction", document.metadata)
        self.assertNotIn("category", document.metadata)
        self.assertEqual(len(document.metadata["content_sha256"]), 64)

    def test_duplicate_catalog_keys_are_rejected(self) -> None:
        duplicate_catalog = PROJECT_ROOT / "tests" / ".duplicate-catalog.yaml"
        duplicate_catalog.write_text(
            """schema_version: 1
content_roots:
  - knowledge_base
taxonomy: {}
documents:
  duplicate-id:
    title: 一
    content_uri: knowledge_base/forbidden_city/01-history.md
    media_type: text/markdown
    source: https://example.com/one
  duplicate-id:
    title: 二
    content_uri: knowledge_base/forbidden_city/02-highlights.md
    media_type: text/markdown
    source: https://example.com/two
""",
            encoding="utf-8",
        )

        try:
            with self.assertRaises(CatalogError):
                load_catalog(
                    duplicate_catalog,
                    project_root=PROJECT_ROOT,
                )
        finally:
            duplicate_catalog.unlink(missing_ok=True)

    def test_unregistered_content_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            (project_root / "catalog").mkdir()
            (project_root / "raw").mkdir()
            (project_root / "raw" / "registered.txt").write_text(
                "已经登记的内容。",
                encoding="utf-8",
            )
            (project_root / "raw" / "unregistered.txt").write_text(
                "没有进入 Catalog 的内容。",
                encoding="utf-8",
            )
            (project_root / "catalog" / "catalog.yaml").write_text(
                """schema_version: 1
content_roots:
  - raw
taxonomy: {}
documents:
  registered-document:
    title: 已登记文档
    content_uri: raw/registered.txt
    media_type: text/plain
    source: https://example.com/registered
""",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(CatalogError, "未登记"):
                load_knowledge_base(project_root)


if __name__ == "__main__":
    unittest.main()
