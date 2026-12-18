from __future__ import annotations

from typing import Protocol

from langchain_openai import OpenAIEmbeddings

from rag.config import RagSettings


class EmbeddingModel(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """把待入库文本编码为向量。"""
        ...

    def embed_query(self, text: str) -> list[float]:
        """把查询文本编码为向量。"""
        ...


def create_embedding_model(
    settings: RagSettings,
) -> OpenAIEmbeddings:
    """创建项目统一的 Embedding 客户端。"""
    return OpenAIEmbeddings(
        api_key=settings.siliconflow_api_key,
        base_url=settings.siliconflow_base_url,
        model=settings.embedding_model,
        check_embedding_ctx_length=False,
    )
