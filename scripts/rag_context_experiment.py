from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QDRANT_PATH = PROJECT_ROOT / ".qdrant" / "data"
MANIFEST_DIR = PROJECT_ROOT / ".qdrant" / "manifests"

TOP_K = 5
MAX_CONTEXT_CHARS = 6000

load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class ContextItem:
    citation_id: int
    doc_id: str
    chunk_id: str
    title: str
    section: str
    source: str
    last_verified_at: str | None
    score: float
    content: str


@dataclass(frozen=True)
class ContextBundle:
    text: str
    items: list[ContextItem]


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"缺少环境变量：{name}")
    return value


def load_latest_manifest() -> dict:
    manifest_paths = sorted(MANIFEST_DIR.glob("*.json"))
    if not manifest_paths:
        raise RuntimeError("没有找到 Build Manifest")

    manifest_path = manifest_paths[-1]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print("manifest:", manifest_path.name)
    return manifest


def build_query_filter(
    *,
    attraction: str | None = None,
    category: str | None = None,
) -> Filter | None:
    conditions = []

    for field, value in (
        ("attraction", attraction),
        ("category", category),
    ):
        if value is not None:
            conditions.append(
                FieldCondition(
                    key=field,
                    match=MatchValue(value=value),
                )
            )

    if not conditions:
        return None

    return Filter(must=conditions)


def retrieve(
    *,
    question: str,
    embedding_model: OpenAIEmbeddings,
    client: QdrantClient,
    collection_name: str,
    expected_vector_size: int,
    attraction: str | None = None,
    category: str | None = None,
) -> Sequence[Any]:
    query_vector = embedding_model.embed_query(question)

    if len(query_vector) != expected_vector_size:
        raise RuntimeError(
            f"查询向量维度错误：期望 {expected_vector_size}，实际 {len(query_vector)}"
        )

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=build_query_filter(
            attraction=attraction,
            category=category,
        ),
        limit=TOP_K,
        with_payload=True,
        with_vectors=False,
    )
    return response.points


def build_context(
    points: Sequence[Any],
    *,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> ContextBundle:
    items: list[ContextItem] = []
    blocks: list[str] = []
    seen_chunk_ids: set[str] = set()
    used_chars = 0

    for point in points:
        payload = point.payload or {}

        chunk_id = payload.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            continue
        if chunk_id in seen_chunk_ids:
            continue

        content = str(payload.get("content", "")).strip()
        if not content:
            continue

        doc_id = str(payload.get("doc_id", "unknown-doc"))
        title = str(payload.get("title", doc_id))
        section = str(payload.get("h2") or payload.get("h1") or "未标注章节")
        source = str(payload.get("source", "未知来源"))
        last_verified_at = payload.get("last_verified_at")

        citation_id = len(items) + 1
        header_lines = [
            f"[{citation_id}]",
            f"标题：{title}",
            f"章节：{section}",
            f"来源：{source}",
        ]

        if last_verified_at:
            header_lines.append(f"资料验证时间：{last_verified_at}")

        block = "\n".join(
            [
                *header_lines,
                "内容：",
                content,
            ]
        )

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
                last_verified_at=(
                    str(last_verified_at) if last_verified_at is not None else None
                ),
                score=float(point.score),
                content=content,
            )
        )

    return ContextBundle(
        text="\n\n".join(blocks),
        items=items,
    )


def format_references(items: Sequence[ContextItem]) -> str:
    lines = []

    for item in items:
        line = f"[{item.citation_id}] {item.title} · {item.section}\n    {item.source}"
        if item.last_verified_at:
            line += f"（资料验证时间：{item.last_verified_at}）"
        lines.append(line)

    return "\n".join(lines)


def main() -> None:
    manifest = load_latest_manifest()
    configured_model = require_env("EMBEDDING_MODEL")

    if configured_model != manifest["embedding_model"]:
        raise RuntimeError("当前 Embedding 模型与索引不一致")

    embedding_model = OpenAIEmbeddings(
        api_key=require_env("SILICONFLOW_API_KEY"),
        base_url=require_env("SILICONFLOW_BASE_URL"),
        model=configured_model,
        check_embedding_ctx_length=False,
    )

    question = "故宫博物院成立于哪一天？"

    client = QdrantClient(path=str(QDRANT_PATH))

    try:
        points = retrieve(
            question=question,
            embedding_model=embedding_model,
            client=client,
            collection_name=manifest["collection_name"],
            expected_vector_size=manifest["vector_size"],
            attraction="forbidden_city",
        )

        bundle = build_context(points)

        print("=" * 60)
        print("问题：", question)
        print("=" * 60)
        print("组装后的 Context：\n")
        print(bundle.text)
        print("\n" + "=" * 60)
        print("程序保存的引用映射：\n")
        print(format_references(bundle.items))
    finally:
        client.close()


if __name__ == "__main__":
    main()
