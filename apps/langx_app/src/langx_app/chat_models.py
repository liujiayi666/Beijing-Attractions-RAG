from __future__ import annotations

from langchain_openai import ChatOpenAI

from langx_app.config import LangxRagSettings


def create_chat_model(
    settings: LangxRagSettings,
) -> ChatOpenAI:
    return ChatOpenAI(
        api_key=settings.siliconflow_api_key,
        base_url=settings.siliconflow_base_url,
        model=settings.siliconflow_chat_model,
        temperature=settings.chat_temperature,
    )
