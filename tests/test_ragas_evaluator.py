from __future__ import annotations

import asyncio
import math
import unittest
from types import SimpleNamespace
from typing import Any

from rag.evaluation.cases import EvaluationCase

try:
    from rag.evaluation.ragas_evaluator import RagasEvaluator
except ModuleNotFoundError:
    RagasEvaluator = None  # type: ignore[assignment,misc]


def make_case(case_id: str = "q04") -> EvaluationCase:
    return EvaluationCase(
        id=case_id,
        question="天坛占地多少公顷？",
        response="天坛占地273公顷。",
        reference="天坛占地273公顷。",
        retrieved_contexts=("天坛占地273公顷。", "天坛位于北京。"),
        manual_review={
            "status": "reviewed",
            "answer_correct": True,
        },
    )


class FakeMetric:
    def __init__(
        self,
        *,
        value: Any = 0.75,
        reason: str | None = "测试理由",
        error: Exception | None = None,
    ) -> None:
        self.value = value
        self.reason = reason
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def ascore(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)

        if self.error is not None:
            raise self.error

        return SimpleNamespace(
            value=self.value,
            reason=self.reason,
        )


class FakeClient:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def make_evaluator(
    *,
    faithfulness: FakeMetric | None = None,
    answer_relevancy: FakeMetric | None = None,
    context_precision: FakeMetric | None = None,
    context_recall: FakeMetric | None = None,
    owns_client: bool = False,
) -> tuple[Any, dict[str, FakeMetric], FakeClient]:
    metrics = {
        "faithfulness": faithfulness or FakeMetric(value=1.0),
        "answer_relevancy": answer_relevancy or FakeMetric(value=0.8),
        "context_precision": context_precision or FakeMetric(value=0.7),
        "context_recall": context_recall or FakeMetric(value=0.6),
    }
    client = FakeClient()

    evaluator = object.__new__(RagasEvaluator)
    evaluator._faithfulness = metrics["faithfulness"]
    evaluator._answer_relevancy = metrics["answer_relevancy"]
    evaluator._context_precision = metrics["context_precision"]
    evaluator._context_recall = metrics["context_recall"]
    evaluator._client = client
    evaluator._owns_client = owns_client

    return evaluator, metrics, client


@unittest.skipIf(
    RagasEvaluator is None,
    "需要安装 evaluation extra：uv sync --extra evaluation",
)
class RagasEvaluatorTests(unittest.TestCase):
    def test_score_case_maps_fields_to_each_metric(self) -> None:
        evaluator, metrics, _ = make_evaluator()
        case = make_case()

        result = asyncio.run(evaluator.score_case(case))

        self.assertEqual(result["id"], "q04")
        self.assertEqual(result["context_count"], 2)
        self.assertEqual(
            result["manual_review"],
            {"status": "reviewed", "answer_correct": True},
        )
        self.assertEqual(
            {
                name: value["value"]
                for name, value in result["scores"].items()
            },
            {
                "faithfulness": 1.0,
                "answer_relevancy": 0.8,
                "context_precision": 0.7,
                "context_recall": 0.6,
            },
        )

        self.assertEqual(
            metrics["faithfulness"].calls[0],
            {
                "user_input": case.question,
                "response": case.response,
                "retrieved_contexts": list(case.retrieved_contexts),
            },
        )
        self.assertEqual(
            metrics["answer_relevancy"].calls[0],
            {
                "user_input": case.question,
                "response": case.response,
            },
        )
        self.assertEqual(
            metrics["context_precision"].calls[0],
            {
                "user_input": case.question,
                "reference": case.reference,
                "retrieved_contexts": list(case.retrieved_contexts),
            },
        )
        self.assertEqual(
            metrics["context_recall"].calls[0],
            {
                "user_input": case.question,
                "retrieved_contexts": list(case.retrieved_contexts),
                "reference": case.reference,
            },
        )

    def test_metric_error_does_not_discard_other_scores(self) -> None:
        evaluator, _, _ = make_evaluator(
            faithfulness=FakeMetric(error=RuntimeError("评委失败")),
        )

        result = asyncio.run(evaluator.score_case(make_case()))

        faithfulness = result["scores"]["faithfulness"]
        self.assertIsNone(faithfulness["value"])
        self.assertEqual(
            faithfulness["error"],
            "RuntimeError: 评委失败",
        )
        self.assertEqual(result["scores"]["answer_relevancy"]["value"], 0.8)
        self.assertEqual(result["scores"]["context_precision"]["value"], 0.7)
        self.assertEqual(result["scores"]["context_recall"]["value"], 0.6)

    def test_non_finite_and_invalid_values_become_none(self) -> None:
        evaluator, _, _ = make_evaluator(
            faithfulness=FakeMetric(value=float("nan"), reason="nan"),
            context_recall=FakeMetric(value="not-a-number"),
        )

        result = asyncio.run(evaluator.score_case(make_case()))

        self.assertIsNone(result["scores"]["faithfulness"]["value"])
        self.assertEqual(
            result["scores"]["faithfulness"]["reason"],
            "nan",
        )
        self.assertIsNone(result["scores"]["context_recall"]["value"])

        self.assertIsNone(
            RagasEvaluator._serialize_result(
                SimpleNamespace(value=math.inf)
            )["value"]
        )

    def test_evaluate_processes_cases_in_order(self) -> None:
        evaluator, metrics, _ = make_evaluator()
        cases = [make_case("q01"), make_case("q04")]

        results = asyncio.run(evaluator.evaluate(cases))

        self.assertEqual([result["id"] for result in results], ["q01", "q04"])

        for metric in metrics.values():
            self.assertEqual(len(metric.calls), 2)

    def test_close_owns_and_async_context_manager(self) -> None:
        owned_evaluator, _, owned_client = make_evaluator(owns_client=True)

        asyncio.run(owned_evaluator.close())
        self.assertTrue(owned_client.closed)

        injected_evaluator, _, injected_client = make_evaluator(
            owns_client=False
        )
        asyncio.run(injected_evaluator.close())
        self.assertFalse(injected_client.closed)

        context_evaluator, _, context_client = make_evaluator(
            owns_client=True
        )

        async def run_context_manager() -> None:
            async with context_evaluator as entered:
                self.assertIs(entered, context_evaluator)

        asyncio.run(run_context_manager())
        self.assertTrue(context_client.closed)


if __name__ == "__main__":
    unittest.main()
