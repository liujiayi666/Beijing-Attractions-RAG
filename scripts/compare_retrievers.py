from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rag.config import RagSettings
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.qdrant_store import scroll_all_payloads
from rag.retrieval.retriever import QdrantRetriever, RetrievedChunk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTION_BANK = PROJECT_ROOT / "tests" / "question_bank.yaml"

TOP_K = 5
CANDIDATE_K = 20
RANK_CONSTANT = 60


@dataclass(frozen=True)
class Metrics:
    hit: float
    recall: float
    mrr: float


def load_answerable_cases() -> list[dict[str, Any]]:
    data = yaml.safe_load(QUESTION_BANK.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list):
        raise RuntimeError("question_bank.yaml 缺少 cases 列表")

    return [
        case
        for case in cases
        if case.get("answerable") is True and case.get("expected_doc_ids")
    ]


def evaluate(hits: list[RetrievedChunk], expected_doc_ids: set[str]) -> Metrics:
    doc_ids = [str(hit.payload.get("doc_id", "")) for hit in hits[:TOP_K]]

    first_relevant_rank: int | None = None
    for rank, doc_id in enumerate(doc_ids, start=1):
        if doc_id in expected_doc_ids:
            first_relevant_rank = rank
            break

    found_docs = expected_doc_ids.intersection(doc_ids)

    return Metrics(
        hit=1.0 if first_relevant_rank is not None else 0.0,
        recall=len(found_docs) / len(expected_doc_ids),
        mrr=(0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank),
    )


def main() -> None:
    settings = RagSettings()
    cases = load_answerable_cases()

    totals = {
        name: {"hit": 0.0, "recall": 0.0, "mrr": 0.0}
        for name in ("dense", "bm25", "hybrid")
    }

    with QdrantRetriever(settings) as dense:
        payloads = scroll_all_payloads(
            dense.client,
            collection_name=dense.collection_name,
        )
        bm25 = BM25Retriever(
            payloads,
            default_top_k=CANDIDATE_K,
        )

        for case in cases:
            filters = case.get("filters") or {}
            expected = set(case["expected_doc_ids"])

            dense_candidates = dense.retrieve(
                case["question"],
                top_k=CANDIDATE_K,
                attraction=filters.get("attraction"),
                category=filters.get("category"),
            )
            bm25_candidates = bm25.retrieve(
                case["question"],
                top_k=CANDIDATE_K,
                attraction=filters.get("attraction"),
                category=filters.get("category"),
            )
            hybrid_hits = reciprocal_rank_fusion(
                [dense_candidates, bm25_candidates],
                rank_constant=RANK_CONSTANT,
                limit=TOP_K,
            )

            results = {
                "dense": dense_candidates[:TOP_K],
                "bm25": bm25_candidates[:TOP_K],
                "hybrid": hybrid_hits,
            }

            print(f"\n{case['id']} {case['question']}")

            for name, hits in results.items():
                metrics = evaluate(hits, expected)
                totals[name]["hit"] += metrics.hit
                totals[name]["recall"] += metrics.recall
                totals[name]["mrr"] += metrics.mrr

                found_docs = list(
                    dict.fromkeys(str(hit.payload.get("doc_id", "")) for hit in hits)
                )
                print(
                    f"  {name:6} "
                    f"hit={metrics.hit:.0f} "
                    f"recall={metrics.recall:.2f} "
                    f"mrr={metrics.mrr:.3f} "
                    f"docs={found_docs}"
                )

    count = len(cases)
    print("\n平均指标：")
    for name, values in totals.items():
        print(
            f"{name:6} "
            f"Hit@5={values['hit'] / count:.3f} "
            f"Recall@5={values['recall'] / count:.3f} "
            f"MRR@5={values['mrr'] / count:.3f}"
        )


if __name__ == "__main__":
    main()
