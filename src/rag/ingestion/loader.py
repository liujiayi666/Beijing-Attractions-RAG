from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document

from rag.catalog import Catalog, CatalogEntry, load_catalog
from rag.ingestion.adapters import load_source_text


class ContentChangedDuringReadError(RuntimeError):
    """Raised when source bytes change while a snapshot is being parsed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_entry(entry: CatalogEntry) -> Document:
    hash_before_read = _sha256(entry.content_path)
    text = load_source_text(entry.content_path, entry.media_type)
    hash_after_read = _sha256(entry.content_path)

    if hash_before_read != hash_after_read:
        raise ContentChangedDuringReadError(
            f"{entry.content_uri} 在读取过程中发生变化，请重新构建快照"
        )

    metadata = entry.to_metadata()
    metadata["content_sha256"] = hash_after_read
    return Document(page_content=text, metadata=metadata)


def load_documents_from_catalog(catalog: Catalog) -> list[Document]:
    """Build normalized Documents from a validated catalog."""
    return [_load_entry(entry) for entry in catalog.entries]


def load_knowledge_base(
    project_root: str | Path = ".",
) -> list[Document]:
    """Load the catalog and return normalized source Documents."""
    root = Path(project_root).resolve()
    catalog = load_catalog(
        root / "catalog" / "catalog.yaml",
        project_root=root,
    )
    return load_documents_from_catalog(catalog)
