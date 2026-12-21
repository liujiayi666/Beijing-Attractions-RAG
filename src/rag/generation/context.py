from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rag.retrieval.retriever import RetrievedChunk


@dataclass(frozen=True)
class ContextItem:
    citation_id: int
    doc_id: str
    chunk_id: str
    title: str
    section: str | None
    source: str
    last_verified_at: str | None
    score: float
    content: str


@dataclass(frozen=True)
class ContextBundle:
    text: str
    items: tuple[ContextItem, ...]


def _first_text(
    payload: dict[str, Any],
    *keys: str,
) -> str | None:
    for key in keys:
        value = payload.get(key)
        if value is None:
            continue

        text = str(value).strip()
        if text:
            return text

    return None


def _required_text(
    payload: dict[str, Any],
    key: str,
    fallback: str,
) -> str:
    value = payload.get(key)
    if value is None:
        return fallback

    text = str(value).strip()
    return text or fallback


def build_context(
    chunks: Sequence[RetrievedChunk],
    *,
    max_chars: int,
) -> ContextBundle:
    """将检索结果整理为带引用编号、长度受控的 Context。"""
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")

    items: list[ContextItem] = []
    blocks: list[str] = []
    seen_chunk_ids: set[str] = set()
    used_chars = 0

    for chunk in chunks:
        payload = chunk.payload

        chunk_id = payload.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            continue
        if chunk_id in seen_chunk_ids:
            continue

        content = _required_text(payload, "content", "")
        if not content:
            continue

        doc_id = _required_text(payload, "doc_id", "unknown-doc")
        title = _required_text(payload, "title", doc_id)
        section = _first_text(payload, "section", "h2", "h1")
        source = _required_text(payload, "source", "未知来源")

        raw_verified_at = payload.get("last_verified_at")
        last_verified_at = (
            str(raw_verified_at).strip() if raw_verified_at is not None else None
        )
        if not last_verified_at:
            last_verified_at = None

        citation_id = len(items) + 1

        lines = [
            f"[{citation_id}]",
            f"标题：{title}",
        ]
        if section is not None:
            lines.append(f"章节：{section}")
        lines.append(f"来源：{source}")

        if last_verified_at is not None:
            lines.append(f"资料验证时间：{last_verified_at}")

        lines.extend(
            [
                "内容：",
                content,
            ]
        )

        block = "\n".join(lines)

        # 跳过本次放不下的完整证据，不截断正文。
        if used_chars + len(block) > max_chars:
            continue

        seen_chunk_ids.add(chunk_id)
        used_chars += len(block)
        blocks.append(block)

        items.append(
            ContextItem(
                citation_id=citation_id,
                doc_id=doc_id,
                chunk_id=chunk_id,
                title=title,
                section=section,
                source=source,
                last_verified_at=last_verified_at,
                score=chunk.score,
                content=content,
            )
        )

    return ContextBundle(
        text="\n\n".join(blocks),
        items=tuple(items),
    )


def format_references(
    items: Sequence[ContextItem],
) -> str:
    """根据程序保存的引用映射生成参考文献。"""
    lines: list[str] = []

    for item in items:
        label = item.title
        if item.section is not None:
            label += f" · {item.section}"
        line = f"[{item.citation_id}] {label}\n    {item.source}"

        if item.last_verified_at is not None:
            line += f"（资料验证时间：{item.last_verified_at}）"

        lines.append(line)

    return "\n".join(lines)
