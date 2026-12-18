from __future__ import annotations

from pathlib import Path
from typing import Protocol

from rag.ingestion.adapters.errors import SourceFormatError
from rag.ingestion.adapters.markdown import MarkdownAdapter
from rag.ingestion.adapters.plain_text import PlainTextAdapter


class SourceAdapter(Protocol):
    def load(self, path: Path) -> str:
        """Return the source body using a format-specific parser."""


class UnsupportedMediaTypeError(ValueError):
    """Raised when no source adapter is registered for a media type."""


_ADAPTERS: dict[str, SourceAdapter] = {
    "text/markdown": MarkdownAdapter(),
    "text/x-markdown": MarkdownAdapter(),
    "text/plain": PlainTextAdapter(),
}


def load_source_text(path: Path, media_type: str) -> str:
    adapter = _ADAPTERS.get(media_type)
    if adapter is None:
        raise UnsupportedMediaTypeError(
            f"没有适用于媒体类型 {media_type!r} 的适配器"
        )
    return adapter.load(path)


__all__ = [
    "SourceAdapter",
    "SourceFormatError",
    "UnsupportedMediaTypeError",
    "load_source_text",
]
