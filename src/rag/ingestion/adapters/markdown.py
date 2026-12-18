from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import TextLoader

from rag.ingestion.adapters.errors import SourceFormatError


class MarkdownAdapter:
    """Extract content from a content-only Markdown file."""

    def load(self, path: Path) -> str:
        loaded = TextLoader(str(path), encoding="utf-8").load()
        if len(loaded) != 1:
            raise SourceFormatError(
                f"{path}: TextLoader 应返回一份原始 Document"
            )

        text = loaded[0].page_content.strip()
        if not text:
            raise SourceFormatError(f"{path}: Markdown 正文为空")
        if text.startswith("---\n") or text.startswith("---\r\n"):
            raise SourceFormatError(
                f"{path}: 业务 Metadata 必须写入 Catalog，"
                "Markdown 不再允许 Front Matter"
            )

        return text
