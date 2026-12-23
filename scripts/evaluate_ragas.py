from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from ragas import Dataset, experiment

from rag.config import RagSettings
from rag.evaluation.cases import EvaluationCase, load_cases
from rag.evaluation.ragas_evaluator import RagasEvaluator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / ".qdrant" / "evaluations"
RAGAS_ROOT = PROJECT_ROOT / ".qdrant" / "ragas"

METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


@experiment()
async def score_ragas_row(
    row: dict[str, Any],
    evaluator: Any,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    case = EvaluationCase(
        id=str(row["id"]),
        question=str(row["question"]),
        response=str(row["response"]),
        reference=str(row["reference"]),
        retrieved_contexts=tuple(str(context) for context in row["retrieved_contexts"]),
        manual_review=dict(row.get("manual_review") or {}),
    )

    async with semaphore:
        print("evaluating:", case.id, flush=True)
        scored = await evaluator.score_case(case)
        print("completed:", case.id, flush=True)

    return {
        **row,
        "context_count": len(case.retrieved_contexts),
        "scores": scored["scores"],
    }


def find_latest_report() -> Path:
    reports = sorted(
        EVALUATION_DIR.glob("rag_*.json"),
        key=lambda path: path.stat().st_mtime,
    )

    if not reports:
        raise RuntimeError("没有找到 rag_*.json 报告")

    return reports[-1]


def summarize(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    for metric_name in METRIC_NAMES:
        values = [
            case["scores"][metric_name]["value"]
            for case in case_results
            if case["scores"][metric_name].get("value") is not None
        ]

        summary[metric_name] = {
            "valid_count": len(values),
            "missing_count": len(case_results) - len(values),
            "mean": sum(values) / len(values) if values else None,
        }

    return summary


async def run(args: argparse.Namespace) -> int:
    report_path = Path(args.report) if args.report else find_latest_report()
    source_report = json.loads(report_path.read_text(encoding="utf-8"))

    if not isinstance(source_report, dict):
        raise ValueError("评估报告根节点必须是 JSON 对象")

    case_ids = set(args.case_ids) if args.case_ids else None
    cases = load_cases(source_report, case_ids=case_ids)

    settings = RagSettings()
    started_at = datetime.now(UTC)
    timestamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    source_run_id = str(source_report.get("run_id", "unknown"))

    dataset_name = f"ragas_input_{timestamp}"
    experiment_name = f"ragas_eval_{source_run_id}_{timestamp}"

    RAGAS_ROOT.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(
        name=dataset_name,
        backend="local/csv",
        root_dir=str(RAGAS_ROOT),
    )

    for index, case in enumerate(cases):
        dataset.append(
            {
                "case_index": index,
                "id": case.id,
                "question": case.question,
                "response": case.response,
                "reference": case.reference,
                "retrieved_contexts": list(case.retrieved_contexts),
                "manual_review": dict(case.manual_review),
            }
        )

    dataset.save()
    semaphore = asyncio.Semaphore(settings.ragas_max_concurrency)

    async with RagasEvaluator(settings) as evaluator:
        experiment_result = await score_ragas_row.arun(
            dataset,
            name=experiment_name,
            evaluator=evaluator,
            semaphore=semaphore,
        )

    # @experiment 按实际完成顺序追加结果，最终报告按输入题序恢复。
    case_results = sorted(
        list(experiment_result),
        key=lambda row: int(row["case_index"]),
    )

    finished_at = datetime.now(UTC)

    result_report = {
        "schema_version": 1,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "source_report": {
            "path": str(report_path),
            "run_id": source_report.get("run_id"),
            "embedding_model": source_report.get("embedding_model"),
            "chat_model": source_report.get("chat_model"),
            "retrieval": source_report.get("retrieval"),
        },
        "evaluation_config": {
            "ragas_version": version("ragas"),
            "judge_model": settings.ragas_judge_model,
            "embedding_model": settings.ragas_embedding_model,
            "strictness": settings.ragas_strictness,
            "judge_temperature": settings.ragas_judge_temperature,
            "max_concurrency": settings.ragas_max_concurrency,
        },
        "ragas_experiment": {
            "backend": "local/csv",
            "root_dir": str(RAGAS_ROOT),
            "dataset_name": dataset_name,
            "experiment_name": experiment_name,
        },
        "case_count": len(case_results),
        "summary": summarize(case_results),
        "cases": case_results,
    }

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    output_path = EVALUATION_DIR / f"ragas_{source_run_id}_{timestamp}.json"
    output_path.write_text(
        json.dumps(result_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("source_report:", report_path)
    print("source_run_id:", source_run_id)
    print("generator_model:", source_report.get("chat_model"))
    print("ragas_version:", version("ragas"))
    print("judge_model:", settings.ragas_judge_model)
    print("judge_embedding:", settings.ragas_embedding_model)
    print("strictness:", settings.ragas_strictness)
    print("judge_temperature:", settings.ragas_judge_temperature)
    print("max_concurrency:", settings.ragas_max_concurrency)
    print(json.dumps(result_report["summary"], ensure_ascii=False, indent=2))
    print("report:", output_path)
    print("experiment:", experiment_name)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 Ragas 标准 Experiment API 评估 RAG 报告",
    )
    parser.add_argument(
        "report",
        nargs="?",
        help="原始 rag_*.json 报告；省略时选择最新报告",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="只评估指定题号，可重复传入",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查报告到评估样本的映射，不调用评委",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
