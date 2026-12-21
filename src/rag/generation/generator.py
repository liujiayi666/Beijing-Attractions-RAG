from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI

from rag.config import RagSettings
from rag.generation.context import ContextBundle, ContextItem
from rag.generation.prompts import build_messages


class GenerationError(RuntimeError):
    """聊天模型没有返回可用文本时抛出。"""


class ChatModel(Protocol):
    def invoke(self, input: list[BaseMessage]) -> AIMessage:
        """调用聊天模型并返回 AIMessage。"""
        ...


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    references: tuple[ContextItem, ...]
    invalid_citation_ids: tuple[int, ...]


def create_chat_model(settings: RagSettings) -> ChatOpenAI:
    """创建 SiliconFlow OpenAI 兼容聊天客户端。"""
    return ChatOpenAI(
        api_key=settings.siliconflow_api_key,
        base_url=settings.siliconflow_base_url,
        model=settings.siliconflow_chat_model,
        temperature=settings.chat_temperature,
    )


def _message_text(response: AIMessage) -> str:
    content = response.content

    if isinstance(content, str):
        text = content.strip()

    elif isinstance(content, list):
        parts: list[str] = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                block_text = block.get("text")
                if isinstance(block_text, str):
                    parts.append(block_text)

        text = "\n".join(parts).strip()

    else:
        raise GenerationError("Chat 模型返回了无法识别的内容")

    if not text:
        raise GenerationError("Chat 模型返回了空回答")

    return text


def _citation_ids(answer: str) -> list[int]:
    pattern = re.compile(r"\[(\d+)\]")
    ordered_unique_ids: dict[int, None] = {}

    for match in pattern.finditer(answer):
        ordered_unique_ids[int(match.group(1))] = None

    return list(ordered_unique_ids)


def _resolve_references(
    answer: str,
    items: Sequence[ContextItem],
) -> tuple[tuple[ContextItem, ...], tuple[int, ...]]:
    requested_ids = _citation_ids(answer)

    items_by_id = {item.citation_id: item for item in items}

    references = tuple(
        items_by_id[citation_id]
        for citation_id in requested_ids
        if citation_id in items_by_id
    )

    invalid_ids = tuple(
        citation_id for citation_id in requested_ids if citation_id not in items_by_id
    )

    return references, invalid_ids


class RagGenerator:
    def __init__(
        self,
        settings: RagSettings,
        *,
        chat_model: ChatModel | None = None,
    ) -> None:
        self.chat_model = (
            chat_model if chat_model is not None else create_chat_model(settings)
        )

    def generate(
        self,
        *,
        question: str,
        bundle: ContextBundle,
    ) -> AnswerResult:
        if not bundle.items:
            return AnswerResult(
                answer="当前资料不足，无法回答。",
                references=(),
                invalid_citation_ids=(),
            )

        response = self.chat_model.invoke(
            build_messages(
                question=question,
                context_text=bundle.text,
            )
        )

        answer = _message_text(response)
        references, invalid_ids = _resolve_references(
            answer,
            bundle.items,
        )

        return AnswerResult(
            answer=answer,
            references=references,
            invalid_citation_ids=invalid_ids,
        )
