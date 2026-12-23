from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from rag.config import RagSettings
from rag.evaluation.cases import EvaluationCase

METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)

class RagasEvaluator:
    def __init__(
        self,
        settings: RagSettings,
        *,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client or AsyncOpenAI(
            api_key=settings.siliconflow_api_key.get_secret_value(),
            base_url=settings.siliconflow_base_url,
        )
        judge_llm = llm_factory(
            settings.ragas_judge_model,
            client = self._client,
            temperature=settings.ragas_judge_temperature
        )
        judge_embeddings = OpenAIEmbeddings(
            client=self._client,
            model=settings.ragas_embedding_model,
        )

        self._faithfulness = Faithfulness(llm=judge_llm)
        self._answer_relevancy = AnswerRelevancy(
            llm=judge_llm,
            embeddings=judge_embeddings,
            strictness=settings.ragas_strictness,
        )
        self._context_precision = ContextPrecisionWithReference(
            llm=judge_llm
        )
        self._context_recall = ContextRecall(llm=judge_llm)

    async def score_case(self, case: EvaluationCase) -> dict[str, Any]:
        callables = {
            "faithfulness": lambda: self._faithfulness.ascore(
                user_input=case.question,
                response=case.response,
                retrieved_contexts=list(case.retrieved_contexts),
            ),
            "answer_relevancy": lambda: self._answer_relevancy.ascore(
                user_input=case.question,
                response=case.response,
            ),
            "context_precision": lambda: self._context_precision.ascore(
                user_input=case.question,
                reference=case.reference,
                retrieved_contexts=list(case.retrieved_contexts),
            ),
            "context_recall": lambda: self._context_recall.ascore(
                user_input=case.question,
                retrieved_contexts=list(case.retrieved_contexts),
                reference=case.reference,
            ),
        }

        scores: dict[str, dict[str, Any]] = {}

        for name in METRIC_NAMES:
            try:
                result = await callables[name]()
            except Exception as error:
                scores[name] = {
                    "value": None,
                    "reason": None,
                    "error": f"{type(error).__name__}: {error}",
                }
                continue

            scores[name] = self._serialize_result(result)

        return {
            "id": case.id,
            "question": case.question,
            "reference": case.reference,
            "context_count": len(case.retrieved_contexts),
            "scores": scores,
            "manual_review": dict(case.manual_review),
        }
    async def evaluate(
        self,
        cases: Sequence[EvaluationCase],
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []

        for case in cases:
            results.append(await self.score_case(case))

        return results

    @staticmethod
    def _serialize_result(result: Any) -> dict[str, Any]:
        try:
            value = float(result.value)
        except (TypeError, ValueError):
            value = None

        if value is not None and not math.isfinite(value):
            value = None

        return {
            "value": value,
            "reason": getattr(result, "reason", None),
        }

    async def close(self) -> None:
        if self._owns_client:
            await self._client.close()

    async def __aenter__(self) -> RagasEvaluator:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()