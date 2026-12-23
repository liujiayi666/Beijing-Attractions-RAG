from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Self

from rag.config import RagSettings
from rag.generation.context import ContextBundle, ContextItem, build_context
from rag.generation.generator import AnswerResult, RagGenerator, create_chat_model
from rag.retrieval.chat_query_planner import ChatQueryPlanner
from rag.retrieval.contracts import Retriever
from rag.retrieval.http_reranker import HttpReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.parent_child import ParentChildRetriever
from rag.retrieval.query_rewrite import MultiQueryRetriever, QueryTrace
from rag.retrieval.reranking import RerankingRetriever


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
    query_trace: QueryTrace | None


def _build_default_retriever(settings: RagSettings) -> Retriever:
    retriever: Retriever = HybridRetriever(settings)
    reranker: HttpReranker | None = None

    try:
        if settings.query_rewrite_enabled:
            planner = ChatQueryPlanner(
                create_chat_model(settings),
                max_queries=settings.query_rewrite_max_queries,
            )
            retriever = MultiQueryRetriever(
                retriever,
                planner,
                per_query_k=settings.query_rewrite_per_query_k,
                max_rewrites=settings.query_rewrite_max_queries,
                default_top_k=settings.default_top_k,
            )

        if settings.parent_child_enabled:
            retriever = ParentChildRetriever(
                retriever,
                child_k=settings.parent_child_candidate_k,
                default_top_k=settings.default_top_k,
            )

        if settings.rerank_enabled:
            endpoint = settings.rerank_endpoint or (
                f"{settings.siliconflow_base_url.rstrip('/')}/rerank"
            )
            api_key_secret = (
                settings.rerank_api_key
                if settings.rerank_api_key is not None
                else settings.siliconflow_api_key
            )
            reranker = HttpReranker(
                api_key=api_key_secret.get_secret_value(),
                endpoint=endpoint,
                model=settings.rerank_model,
                timeout_seconds=settings.rerank_timeout_seconds,
            )
            return RerankingRetriever(
                retriever,
                reranker,
                candidate_k=settings.rerank_candidate_k,
                default_top_k=settings.default_top_k,
            )

        return retriever
    except Exception:
        try:
            retriever.close()
        finally:
            if reranker is not None:
                reranker.close()
        raise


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

        self.retriever: Retriever = (
            _build_default_retriever(settings) if retriever is None else retriever
        )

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
        query_trace = getattr(self.retriever, "last_query_trace", None)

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
            query_trace=query_trace,
        )

    def close(self) -> None:
        if self._owns_retriever:
            self.retriever.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
