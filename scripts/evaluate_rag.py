from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from rag.config import RagSettings
from rag.generation.context import ContextItem
from rag.pipeline import RagPipeline
from rag.retrieval.query_rewrite import QueryTrace
from rag.retrieval.retriever import RetrievedChunk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTION_BANK_PATH = PROJECT_ROOT / "tests" / "question_bank.yaml"


def serialize_reference(item: ContextItem) -> dict[str, Any]:
    return {
        "citation_id": item.citation_id,
        "doc_id": item.doc_id,
        "chunk_id": item.chunk_id,
        "title": item.title,
        "section": item.section,
        "source": item.source,
        "last_verified_at": item.last_verified_at,
        "score": item.score,
    }


def serialize_chunk(
    chunk: RetrievedChunk,
    *,
    rank: int,
) -> dict[str, Any]:
    payload = chunk.payload
    content = str(payload.get("content", ""))

    return {
        "rank": rank,
        "score": float(chunk.score),
        "chunk_id": payload.get("chunk_id"),
        "doc_id": payload.get("doc_id"),
        "title": payload.get("title"),
        "section": payload.get("section") or payload.get("h2"),
        "content_preview": content[:160].replace("\n", " "),
    }


def serialize_query_trace(trace: QueryTrace | None) -> dict[str, Any] | None:
    if trace is None:
        return None

    return {
        "original_question": trace.original_question,
        "queries": list(trace.queries),
        "fallback_used": trace.fallback_used,
        "subquery_results": [
            {
                "query": item.query,
                "results": [
                    serialize_chunk(chunk, rank=rank)
                    for rank, chunk in enumerate(item.results, start=1)
                ],
            }
            for item in trace.subquery_results
        ],
        "fused_results": [
            serialize_chunk(chunk, rank=rank)
            for rank, chunk in enumerate(trace.fused_results, start=1)
        ],
    }


def main() -> int:
    started_at = datetime.now(UTC)
    run_id = (
        started_at.strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )

    settings = RagSettings()
    question_bank = yaml.safe_load(
        QUESTION_BANK_PATH.read_text(encoding="utf-8")
    )
    cases = question_bank["cases"]

    if len(cases) != 20:
        raise RuntimeError(f"测试问题数量应为 20，实际为 {len(cases)}")

    results: list[dict[str, Any]] = []

    with RagPipeline(settings) as pipeline:
        for case in cases:
            filters = case.get("filters") or {}
            attraction = filters.get("attraction")
            category = filters.get("category")

            record: dict[str, Any] = {
                "id": case["id"],
                "scenario": case["scenario"],
                "question": case["question"],
                "filters": {
                    "attraction": attraction,
                    "category": category,
                },
                "answerable": case["answerable"],
                "expected_answer": case["expected_answer"],
                "expected_doc_ids": case.get("expected_doc_ids", []),
                "expected_behavior": case["expected_behavior"],
                "error": None,
                "answer": None,
                "references": [],
                "invalid_citation_ids": [],
                "retrieved_count": 0,
                "context_text": "",
                "query_trace": None,
                "manual_review": {
                    "status": "pending",
                    "answer_correct": None,
                    "grounded": None,
                    "citations_correct": None,
                    "refusal_correct": None,
                    "failure_types": [],
                    "notes": "",
                },
            }

            try:
                response = pipeline.ask(
                    case["question"],
                    attraction=attraction,
                    category=category,
                )

                record.update(
                    {
                        "answer": response.answer,
                        "references": [
                            serialize_reference(item)
                            for item in response.references
                        ],
                        "invalid_citation_ids": list(
                            response.invalid_citation_ids
                        ),
                        "retrieved_count": response.retrieved_count,
                        "context_text": response.context_text,
                        "query_trace": serialize_query_trace(
                            response.query_trace
                        ),
                    }
                )

                print("=" * 72)
                print(
                    f"{case['id']} | {case['scenario']} | "
                    f"answerable={case['answerable']}"
                )
                print("问题：", case["question"])
                print("回答：", response.answer)
                print(
                    "引用：",
                    [
                        item.citation_id
                        for item in response.references
                    ],
                )
                print(
                    "无效编号：",
                    list(response.invalid_citation_ids),
                )

            except Exception as error:
                record["error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                }
                print("=" * 72)
                print(f"{case['id']} 执行失败：{type(error).__name__}")
                print(error)

            results.append(record)

    finished_at = datetime.now(UTC)
    output_dir = PROJECT_ROOT / ".qdrant" / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"rag_{run_id}.json"

    report = {
        "schema_version": 1,
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "embedding_model": settings.embedding_model,
        "chat_model": settings.siliconflow_chat_model,
        "retrieval": {
            "query_rewrite_enabled": settings.query_rewrite_enabled,
            "query_rewrite_max_queries": (
                settings.query_rewrite_max_queries
                if settings.query_rewrite_enabled
                else None
            ),
            "query_rewrite_per_query_k": (
                settings.query_rewrite_per_query_k
                if settings.query_rewrite_enabled
                else None
            ),
            "rerank_enabled": settings.rerank_enabled,
            "rerank_model": (
                settings.rerank_model if settings.rerank_enabled else None
            ),
            "rerank_candidate_k": (
                settings.rerank_candidate_k
                if settings.rerank_enabled
                else None
            ),
        },
        "case_count": len(results),
        "error_count": sum(
            result["error"] is not None
            for result in results
        ),
        "cases": results,
    }

    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 72)
    print("questions:", len(results))
    print("errors:", report["error_count"])
    print("report:", output_path)

    return 0 if report["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
