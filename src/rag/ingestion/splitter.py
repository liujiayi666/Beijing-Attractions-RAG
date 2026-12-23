from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from rag.ingestion.adapters import UnsupportedMediaTypeError

MARKDOWN_MEDIA_TYPES = {"text/markdown", "text/x-markdown"}
PLAIN_TEXT_MEDIA_TYPES = {"text/plain"}

_RECURSIVE_SEPARATORS = [
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    "，",
    " ",
    "",
]

_MARKDOWN_SECTION_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),
        ("##", "h2"),
    ],
    strip_headers=True,
)


@dataclass(frozen=True)
class ChunkingConfig:
    max_tokens: int = 300
    overlap_tokens: int = 40
    encoding_name: str = "cl100k_base"

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens 必须大于 0")
        if self.overlap_tokens < 0:
            raise ValueError("overlap_tokens 不能小于 0")
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens 必须小于 max_tokens")
        if not self.encoding_name.strip():
            raise ValueError("encoding_name 不能为空")


def make_token_counter(
    encoding_name: str = "cl100k_base",
) -> Callable[[str], int]:
    """Create a counter using the tokenizer matching the embedding setup."""
    encoding = tiktoken.get_encoding(encoding_name)

    def count(text: str) -> int:
        return len(encoding.encode(text))

    return count


def _recursive_split(
    text: str,
    *,
    available_tokens: int,
    overlap_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    overlap = min(overlap_tokens, available_tokens // 4)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=available_tokens,
        chunk_overlap=overlap,
        length_function=token_counter,
        separators=_RECURSIVE_SEPARATORS,
        keep_separator=True,
    )
    return splitter.split_text(text)


def _chunk_id(
    *,
    doc_id: str,
    section_index: int,
    part_index: int,
    content: str,
) -> str:
    identity = f"{doc_id}\0{section_index}\0{part_index}\0{content}".encode()
    return hashlib.sha256(identity).hexdigest()


def _parent_id(
    *,
    doc_id: str,
    section_index: int,
    content: str,
) -> str:
    identity = f"parent\0{doc_id}\0{section_index}\0{content}".encode()
    return hashlib.sha256(identity).hexdigest()


def _build_chunks(
    *,
    base_metadata: dict[str, str],
    section_metadata: dict[str, str | int],
    section_index: int,
    header: str,
    bodies: Iterable[str],
    parent_id: str,
    parent_content: str,
    parent_token_count: int,
    config: ChunkingConfig,
    token_counter: Callable[[str], int],
) -> list[Document]:
    chunks: list[Document] = []

    for part_index, body in enumerate(bodies):
        body = body.strip()
        if not body:
            continue

        content = f"{header}{body}"
        token_count = token_counter(content)
        if token_count > config.max_tokens:
            raise RuntimeError(f"{base_metadata['doc_id']} 切分后仍超过 Token 限制")

        metadata = {
            **base_metadata,
            **section_metadata,
            "section_index": section_index,
            "part_index": part_index,
            "token_count": token_count,
            "chunk_id": _chunk_id(
                doc_id=base_metadata["doc_id"],
                section_index=section_index,
                part_index=part_index,
                content=content,
            ),
            "parent_id": parent_id,
            "parent_content": parent_content,
            "parent_token_count": parent_token_count,
        }
        chunks.append(Document(page_content=content, metadata=metadata))

    return chunks


def _split_markdown_sections(document: Document) -> list[Document]:
    sections: list[Document] = []
    preface: list[str] = []  # 序言

    for part in _MARKDOWN_SECTION_SPLITTER.split_text(document.page_content):
        body = part.page_content.strip()

        if "h2" not in part.metadata and not sections:
            if body:
                preface.append(body)
            continue

        if preface:
            body = "\n\n".join([*preface, body])
            preface.clear()

        if not body:
            continue

        sections.append(
            Document(
                page_content=body,
                metadata={
                    **document.metadata,
                    **part.metadata,
                },
            )
        )

    if preface:
        sections.append(
            Document(
                page_content="\n\n".join(preface),
                metadata=document.metadata.copy(),
            )
        )

    return sections


def _markdown_header(section: Document) -> str:
    title = section.metadata["title"]
    heading = section.metadata.get("h2")
    if heading:
        return f"# {title}\n## {heading}\n\n"
    return f"# {title}\n\n"


def _split_markdown_document(
    document: Document,
    *,
    config: ChunkingConfig,
    token_counter: Callable[[str], int],
) -> list[Document]:
    chunks: list[Document] = []
    for section_index, section in enumerate(_split_markdown_sections(document)):
        header = _markdown_header(section)
        available_tokens = config.max_tokens - token_counter(header)
        if available_tokens <= 0:
            raise ValueError(
                f"{document.metadata['doc_id']} 的标题上下文超过 Token 预算"
            )

        if token_counter(section.page_content) <= available_tokens:
            bodies = [section.page_content]
        else:
            bodies = _recursive_split(
                section.page_content,
                available_tokens=available_tokens,
                overlap_tokens=config.overlap_tokens,
                token_counter=token_counter,
            )

        body = section.page_content.strip()
        parent_content = f"{header}{body}"
        parent_token_count = token_counter(parent_content)
        parent_id = _parent_id(
            doc_id=document.metadata["doc_id"],
            section_index=section_index,
            content=parent_content,
        )

        chunks.extend(
            _build_chunks(
                base_metadata=document.metadata,
                section_metadata=section.metadata,
                section_index=section_index,
                header=header,
                bodies=bodies,
                parent_id=parent_id,
                parent_content=parent_content,
                parent_token_count=parent_token_count,
                config=config,
                token_counter=token_counter,
            )
        )

    return chunks


def _split_plain_text_document(
    document: Document,
    *,
    config: ChunkingConfig,
    token_counter: Callable[[str], int],
) -> list[Document]:
    title = document.metadata["title"]
    header = f"{title}\n\n"
    body = document.page_content.strip()
    if not body:
        raise ValueError(f"{document.metadata['doc_id']} 的正文为空")

    available_tokens = config.max_tokens - token_counter(header)
    if available_tokens <= 0:
        raise ValueError(f"{document.metadata['doc_id']} 的标题上下文超过 Token 预算")

    if token_counter(body) <= available_tokens:
        bodies = [body]
    else:
        bodies = _recursive_split(
            body,
            available_tokens=available_tokens,
            overlap_tokens=config.overlap_tokens,
            token_counter=token_counter,
        )
    body = document.page_content.strip()
    parent_content = f"{header}{body}"
    parent_token_count = token_counter(parent_content)
    parent_id = _parent_id(
        doc_id=document.metadata["doc_id"],
        section_index=0,
        content=parent_content,
    )

    return _build_chunks(
        base_metadata=document.metadata,
        section_metadata={},
        section_index=0,
        header=header,
        bodies=bodies,
        parent_id=parent_id,
        parent_content=parent_content,
        parent_token_count=parent_token_count,
        config=config,
        token_counter=token_counter,
    )


def split_documents(
    documents: Iterable[Document],
    *,
    config: ChunkingConfig | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> list[Document]:
    """Split normalized documents according to their declared media type."""
    config = config or ChunkingConfig()
    token_counter = token_counter or make_token_counter(config.encoding_name)
    chunks: list[Document] = []

    for document in documents:
        media_type = document.metadata.get("media_type")

        if media_type in MARKDOWN_MEDIA_TYPES:
            chunks.extend(
                _split_markdown_document(
                    document,
                    config=config,
                    token_counter=token_counter,
                )
            )
        elif media_type in PLAIN_TEXT_MEDIA_TYPES:
            chunks.extend(
                _split_plain_text_document(
                    document,
                    config=config,
                    token_counter=token_counter,
                )
            )
        else:
            raise UnsupportedMediaTypeError(
                f"没有适用于媒体类型 {media_type!r} 的切分策略"
            )

    return chunks
