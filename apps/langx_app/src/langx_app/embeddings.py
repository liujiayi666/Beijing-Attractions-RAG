from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from langx_app.config import LangxRagSettings


def create_embeddings(
    settings: LangxRagSettings,
) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=settings.siliconflow_api_key,
        base_url=settings.siliconflow_base_url,
        model=settings.embedding_model,
        check_embedding_ctx_length=False,
    )
