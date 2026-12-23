from __future__ import annotations

import asyncio
import tempfile
import unittest
from typing import Any

from rag.evaluation.cases import EvaluationCase

try:
    from ragas import Dataset

    from scripts.evaluate_ragas import (
        METRIC_NAMES,
        score_ragas_row,
        summarize,
    )
except ModuleNotFoundError:
    Dataset = None  # type: ignore[assignment,misc]
    METRIC_NAMES = ()
    score_ragas_row = None
    summarize = None


def make_row(index: int, case_id: str) -> dict[str, Any]:
    return {
        "case_index": index,
        "id": case_id,
        "question": f"问题-{case_id}",
        "response": f"回答-{case_id}",
        "reference": f"参考答案-{case_id}",
        "retrieved_contexts": [f"Context-{case_id}-1", f"Context-{case_id}-2"],
        "manual_review": {
            "status": "reviewed",
            "answer_correct": True,
        },
    }


class FakeEvaluator:
    def __init__(self) -> None:
        self.cases: list[EvaluationCase] = []
        self.active = 0
        self.max_active = 0

    async def score_case(self, case: EvaluationCase) -> dict[str, Any]:
        self.cases.append(case)
        self.active += 1
        self.max_active = max(self.max_active, self.active)

        try:
            await asyncio.sleep(0.01 if case.id == "q01" else 0.001)
        finally:
            self.active -= 1

        return {
            "scores": {
                metric_name: {
                    "value": 0.5,
                    "reason": None,
                }
                for metric_name in (
                    "faithfulness",
                    "answer_relevancy",
                    "context_precision",
                    "context_recall",
                )
            }
        }


@unittest.skipIf(
    Dataset is None,
    "需要安装 evaluation extra：uv sync --extra evaluation",
)
class EvaluateRagasScriptTests(unittest.TestCase):
    def test_experiment_row_converts_case_and_preserves_row_fields(self) -> None:
        evaluator = FakeEvaluator()
        row = make_row(2, "q04")

        result = asyncio.run(
            score_ragas_row(
                row,
                evaluator=evaluator,
                semaphore=asyncio.Semaphore(1),
            )
        )

        self.assertEqual(result["id"], "q04")
        self.assertEqual(result["case_index"], 2)
        self.assertEqual(result["context_count"], 2)
        self.assertEqual(result["manual_review"]["status"], "reviewed")
        self.assertEqual(set(result["scores"]), set(METRIC_NAMES))

        case = evaluator.cases[0]
        self.assertEqual(case.id, "q04")
        self.assertEqual(case.question, "问题-q04")
        self.assertEqual(case.response, "回答-q04")
        self.assertEqual(case.reference, "参考答案-q04")
        self.assertEqual(
            case.retrieved_contexts,
            ("Context-q04-1", "Context-q04-2"),
        )

    def test_standard_ragas_experiment_runs_rows_with_bounded_concurrency(self) -> None:
        evaluator = FakeEvaluator()

        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Dataset(
                name="test_input",
                backend="local/csv",
                root_dir=temporary_directory,
            )

            for index, case_id in enumerate(("q01", "q02", "q03")):
                dataset.append(make_row(index, case_id))

            dataset.save()
            semaphore = asyncio.Semaphore(2)

            experiment_result = asyncio.run(
                score_ragas_row.arun(
                    dataset,
                    name="test_experiment",
                    evaluator=evaluator,
                    semaphore=semaphore,
                )
            )

        results = list(experiment_result)

        self.assertEqual(
            {row["id"] for row in results},
            {"q01", "q02", "q03"},
        )
        self.assertLessEqual(evaluator.max_active, 2)
        self.assertEqual(len(evaluator.cases), 3)
        self.assertTrue(
            all(set(row["scores"]) == set(METRIC_NAMES) for row in results)
        )

    def test_summarize_ignores_missing_values(self) -> None:
        results = []

        for values in (
            {
                "faithfulness": 1.0,
                "answer_relevancy": 0.8,
                "context_precision": 0.7,
                "context_recall": 0.6,
            },
            {
                "faithfulness": None,
                "answer_relevancy": 0.4,
                "context_precision": None,
                "context_recall": 1.0,
            },
        ):
            results.append(
                {
                    "scores": {
                        metric_name: {"value": value}
                        for metric_name, value in values.items()
                    }
                }
            )

        summary = summarize(results)

        self.assertEqual(summary["faithfulness"]["valid_count"], 1)
        self.assertEqual(summary["faithfulness"]["missing_count"], 1)
        self.assertEqual(summary["faithfulness"]["mean"], 1.0)
        self.assertAlmostEqual(summary["answer_relevancy"]["mean"], 0.6)
        self.assertEqual(summary["context_precision"]["valid_count"], 1)
        self.assertEqual(summary["context_recall"]["mean"], 0.8)


if __name__ == "__main__":
    unittest.main()
