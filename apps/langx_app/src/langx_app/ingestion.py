from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from tiktoken import get_encoding

from langx_app.config import LangxRagSettings
from langx_app.ids import point_id_for_chunk


class IngestionError(RuntimeError):
    """源资料不满足 LangChain ingestion 约束时抛出。"""


def _required_text(
    entry: dict[str, Any],
    key: str,
    *,
    doc_id: str,
) -> str:
    value = entry.get(key)

    if not isinstance(value, str) or not value.strip():
        raise IngestionError(f"{doc_id} 缺少有效 {key}")

    return value.strip()


def _chunk_id(
    *,
    doc_id: str,
    section_index: int,
    part_index: int,
    content: str,
) -> str:
    identity = (
        f"{doc_id}\0{section_index}\0{part_index}\0{content}"
    ).encode()
    return hashlib.sha256(identity).hexdigest()


def load_documents(
    settings: LangxRagSettings,
    *,
    repository_root: Path | None = None,
) -> list[Document]:
    repository_root = repository_root or settings.repository_root
    catalog_path = repository_root / "catalog" / "catalog.yaml"

    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))

    if not isinstance(catalog, dict):
        raise IngestionError("Catalog 根节点必须是对象")

    entries = catalog.get("documents")

    if not isinstance(entries, dict) or not entries:
        raise IngestionError("Catalog 缺少 documents")

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
        ],
        strip_headers=False,
    )

    recursive_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=300,
        chunk_overlap=40,
        keep_separator=True,
    )

    encoding = get_encoding("cl100k_base")
    documents: list[Document] = []

    for doc_id, entry in entries.items():
        if not isinstance(entry, dict):
            raise IngestionError(f"{doc_id} 必须是对象")

        media_type = _required_text(
            entry,
            "media_type",
            doc_id=doc_id,
        )

        if media_type != "text/markdown":
            raise IngestionError(
                f"{doc_id} 当前只支持 Markdown，实际为 {media_type}"
            )

        content_uri = _required_text(
            entry,
            "content_uri",
            doc_id=doc_id,
        )
        source_path = repository_root / content_uri
        raw_text = source_path.read_text(encoding="utf-8").strip()

        if not raw_text:
            raise IngestionError(f"{doc_id} 正文为空")

        base_metadata: dict[str, Any] = {
            "doc_id": doc_id,
            "title": _required_text(
                entry,
                "title",
                doc_id=doc_id,
            ),
            "media_type": media_type,
            "source": _required_text(
                entry,
                "source",
                doc_id=doc_id,
            ),
            "content_sha256": hashlib.sha256(
                raw_text.encode("utf-8")
            ).hexdigest(),
        }

        for optional_key in (
            "attraction",
            "category",
            "last_verified_at",
            "review_after",
        ):
            if optional_key in entry:
                base_metadata[optional_key] = str(entry[optional_key])

        sections = markdown_splitter.split_text(raw_text)

        for section_index, section in enumerate(sections):
            section.metadata = {
                **base_metadata,
                **section.metadata,
            }

            for part_index, part in enumerate(
                recursive_splitter.split_documents([section])
            ):
                content = part.page_content.strip()

                if not content:
                    continue

                token_count = len(
                    encoding.encode(
                        content,
                        disallowed_special=(),
                    )
                )
                chunk_id = _chunk_id(
                    doc_id=doc_id,
                    section_index=section_index,
                    part_index=part_index,
                    content=content,
                )

                metadata = {
                    **part.metadata,
                    "section_index": section_index,
                    "part_index": part_index,
                    "token_count": token_count,
                    "chunk_id": chunk_id,
                }

                documents.append(
                    Document(
                        id=point_id_for_chunk(chunk_id),
                        page_content=content,
                        metadata=metadata,
                    )
                )

    return documents
