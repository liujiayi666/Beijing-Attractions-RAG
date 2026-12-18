from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import TextLoader

from rag.ingestion.adapters.errors import SourceFormatError


class PlainTextAdapter:
    """Extract content from a UTF-8 plain-text file."""

    def load(self, path: Path) -> str:
        loaded = TextLoader(str(path), encoding="utf-8").load()
        if len(loaded) != 1:
            raise SourceFormatError(
                f"{path}: TextLoader 应返回一份原始 Document"
            )

        text = loaded[0].page_content.strip()
        if not text:
            raise SourceFormatError(f"{path}: 纯文本正文为空")

        return text
