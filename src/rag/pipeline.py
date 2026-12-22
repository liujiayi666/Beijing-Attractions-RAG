from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Self

from rag.config import RagSettings
from rag.generation.context import ContextBundle, ContextItem, build_context
from rag.generation.generator import AnswerResult, RagGenerator
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.retriever import RetrievedChunk


class Retriever(Protocol):
    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        attraction: str | None = None,
        category: str | None = None,
    ) -> list[RetrievedChunk]: ...

    def close(self) -> None: ...


class Generator(Protocol):
    def generate(
        self,
        *,
        question: str,
        bundle: ContextBundle,
    ) -> AnswerResult: ...


@dataclass(frozen=True)
class RagResponse:
    question: str
    answer: str
    references: tuple[ContextItem, ...]
    invalid_citation_ids: tuple[int, ...]
    context_text: str
    retrieved_count: int


class RagPipeline:
    def __init__(
        self,
        settings: RagSettings,
        *,
        retriever: Retriever | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.settings = settings
        self._owns_retriever = retriever is None

        if retriever is None:
            self.retriever: Retriever = HybridRetriever(settings)
        else:
            self.retriever = retriever

        try:
            self.generator: Generator = (
                generator if generator is not None else RagGenerator(settings)
            )
        except Exception:
            # Generator 创建失败时，释放本 Pipeline 自己创建的 Retriever。
            if self._owns_retriever:
                self.retriever.close()
            raise

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        attraction: str | None = None,
        category: str | None = None,
    ) -> RagResponse:
        if not question.strip():
            raise ValueError("问题不能为空")

        chunks = self.retriever.retrieve(
            question,
            top_k=top_k,
            attraction=attraction,
            category=category,
        )

        bundle = build_context(
            chunks,
            max_chars=self.settings.context_max_chars,
        )

        result = self.generator.generate(
            question=question,
            bundle=bundle,
        )

        return RagResponse(
            question=question,
            answer=result.answer,
            references=result.references,
            invalid_citation_ids=result.invalid_citation_ids,
            context_text=bundle.text,
            retrieved_count=len(chunks),
        )

    def close(self) -> None:
        if self._owns_retriever:
            self.retriever.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
