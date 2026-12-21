from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QDRANT_PATH = PROJECT_ROOT / ".qdrant" / "data"
MANIFEST_DIR = PROJECT_ROOT / ".qdrant" / "manifests"
EVALUATION_DIR = PROJECT_ROOT / ".qdrant" / "evaluations"
QUESTION_BANK_PATH = PROJECT_ROOT / "tests" / "question_bank.yaml"

TOP_K = 5

load_dotenv(PROJECT_ROOT / ".env")


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"缺少环境变量：{name}")
    return value


def load_latest_manifest() -> dict:
    manifest_paths = sorted(MANIFEST_DIR.glob("*.json"))
    if not manifest_paths:
        raise RuntimeError("没有找到 Build Manifest，请先执行入库")

    manifest_path = manifest_paths[-1]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    print("manifest:", manifest_path.name)
    return manifest


def build_query_filter(filters: dict) -> Filter | None:
    conditions = []

    for field in ("attraction", "category"):
        value = filters.get(field)
        if value is not None:
            conditions.append(
                FieldCondition(
                    key=field,
                    match=MatchValue(value=value),
                )
            )

    if not conditions:
        return None

    return Filter(must=conditions)


def evaluate_case(
    *,
    case: dict,
    embedding_model: OpenAIEmbeddings,
    client: QdrantClient,
    collection_name: str,
    expected_vector_size: int,
) -> dict:
    question = case["question"]
    query_vector = embedding_model.embed_query(question)

    if len(query_vector) != expected_vector_size:
        raise RuntimeError(
            f"{case['id']} 查询向量维度错误："
            f"期望 {expected_vector_size}，实际 {len(query_vector)}"
        )

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=build_query_filter(case["filters"]),
        limit=TOP_K,
        with_payload=True,
        with_vectors=False,
    )

    retrieved_doc_ids: list[str] = []
    top_chunks: list[dict] = []

    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        doc_id = payload.get("doc_id")

        if doc_id and doc_id not in retrieved_doc_ids:
            retrieved_doc_ids.append(doc_id)

        content = payload.get("content", "")
        top_chunks.append(
            {
                "rank": rank,
                "score": float(point.score),
                "doc_id": doc_id,
                "h2": payload.get("h2"),
                "chunk_id": payload.get("chunk_id"),
                "content_preview": content[:160].replace("\n", " "),
            }
        )

    expected_doc_ids = list(case.get("expected_doc_ids", []))
    expected_ranks = {
        doc_id: (
            retrieved_doc_ids.index(doc_id) + 1 if doc_id in retrieved_doc_ids else None
        )
        for doc_id in expected_doc_ids
    }

    if case["answerable"]:
        matched = [
            doc_id for doc_id in expected_doc_ids if expected_ranks[doc_id] is not None
        ]
        missing = [
            doc_id for doc_id in expected_doc_ids if expected_ranks[doc_id] is None
        ]
        evidence_recall = len(matched) / len(expected_doc_ids)
        full_evidence = not missing
        relevant_positions = [
            rank for rank in expected_ranks.values() if rank is not None
        ]
        first_relevant_rank = min(relevant_positions, default=None)
    else:
        matched = []
        missing = []
        evidence_recall = None
        full_evidence = None
        first_relevant_rank = None

    return {
        "id": case["id"],
        "scenario": case["scenario"],
        "question": question,
        "filters": case["filters"],
        "answerable": case["answerable"],
        "expected_doc_ids": expected_doc_ids,
        "retrieved_doc_ids": retrieved_doc_ids,
        "expected_ranks": expected_ranks,
        "matched_expected_doc_ids": matched,
        "missing_expected_doc_ids": missing,
        "first_relevant_rank": first_relevant_rank,
        "evidence_recall": evidence_recall,
        "full_evidence": full_evidence,
        "top_chunks": top_chunks,
    }


def summarize(results: list[dict]) -> dict:
    answerable_results = [result for result in results if result["answerable"]]

    mean_recall = sum(result["evidence_recall"] for result in answerable_results) / len(
        answerable_results
    )

    full_evidence_count = sum(
        bool(result["full_evidence"]) for result in answerable_results
    )

    by_scenario = {}

    for scenario in (
        "single_fact",
        "metadata_filter",
        "multi_evidence",
    ):
        scenario_results = [
            result for result in answerable_results if result["scenario"] == scenario
        ]
        if not scenario_results:
            continue

        by_scenario[scenario] = {
            "count": len(scenario_results),
            "mean_evidence_recall": sum(
                result["evidence_recall"] for result in scenario_results
            )
            / len(scenario_results),
            "full_evidence_rate": sum(
                bool(result["full_evidence"]) for result in scenario_results
            )
            / len(scenario_results),
        }

    return {
        "answerable_count": len(answerable_results),
        "unanswerable_count": len(results) - len(answerable_results),
        "mean_evidence_recall_at_k": mean_recall,
        "full_evidence_rate_at_k": (full_evidence_count / len(answerable_results)),
        "by_scenario": by_scenario,
    }


def main() -> None:
    manifest = load_latest_manifest()
    collection_name = manifest["collection_name"]
    manifest_model = manifest["embedding_model"]
    configured_model = require_env("EMBEDDING_MODEL")

    if configured_model != manifest_model:
        raise RuntimeError(
            f"Embedding 模型不一致："
            f"索引 {manifest_model!r}，当前配置 {configured_model!r}"
        )

    question_bank = yaml.safe_load(QUESTION_BANK_PATH.read_text(encoding="utf-8"))
    cases = question_bank["cases"]
    if len(cases) != 20:
        raise RuntimeError(f"测试问题数量异常：{len(cases)}")

    embedding_model = OpenAIEmbeddings(
        api_key=require_env("SILICONFLOW_API_KEY"),
        base_url=require_env("SILICONFLOW_BASE_URL"),
        model=configured_model,
        check_embedding_ctx_length=False,
    )

    client = QdrantClient(path=str(QDRANT_PATH))

    try:
        collection_info = client.get_collection(collection_name)
        if collection_info.points_count != manifest["point_count"]:
            raise RuntimeError("Collection Point 数量与 Manifest 不一致")

        results = []

        for case in cases:
            result = evaluate_case(
                case=case,
                embedding_model=embedding_model,
                client=client,
                collection_name=collection_name,
                expected_vector_size=manifest["vector_size"],
            )
            results.append(result)

            if result["answerable"]:
                print(
                    f"{case['id']} "
                    f"recall={result['evidence_recall']:.2f} "
                    f"first_rank={result['first_relevant_rank']} "
                    f"missing={result['missing_expected_doc_ids']}"
                )
            else:
                print(
                    f"{case['id']} unanswerable top_docs={result['retrieved_doc_ids']}"
                )

        summary = summarize(results)

        report = {
            "schema_version": 1,
            "evaluated_at": datetime.now(UTC).isoformat(),
            "build_id": manifest["build_id"],
            "collection_name": collection_name,
            "embedding_model": manifest_model,
            "vector_size": manifest["vector_size"],
            "top_k": TOP_K,
            "summary": summary,
            "cases": results,
        }

        EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
        report_path = (
            EVALUATION_DIR / f"retrieval_{manifest['build_id']}_top{TOP_K}.json"
        )
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("\nsummary:")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("\nreport:", report_path)

    finally:
        client.close()


if __name__ == "__main__":
    main()
