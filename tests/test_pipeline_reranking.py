from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from pydantic import SecretStr

from rag.config import RagSettings
from rag.pipeline import RagPipeline


def make_settings(
    *,
    rerank_enabled: bool,
    query_rewrite_enabled: bool = False,
    parent_child_enabled: bool = False,
    rerank_endpoint: str | None = None,
    rerank_api_key: str | None = None,
) -> RagSettings:
    return RagSettings(
        _env_file=None,
        siliconflow_api_key="embedding-key",
        siliconflow_base_url="https://api.example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
        rerank_enabled=rerank_enabled,
        rerank_endpoint=rerank_endpoint,
        rerank_api_key=(
            SecretStr(rerank_api_key) if rerank_api_key is not None else None
        ),
        rerank_model="test-reranker",
        rerank_candidate_k=17,
        rerank_timeout_seconds=12.5,
        query_rewrite_enabled=query_rewrite_enabled,
        query_rewrite_max_queries=2,
        query_rewrite_per_query_k=5,
        parent_child_enabled=parent_child_enabled,
        parent_child_candidate_k=11,
        default_top_k=4,
    )


class RagPipelineRerankingTests(unittest.TestCase):
    def test_defaults_to_plain_hybrid_retriever(self) -> None:
        settings = make_settings(rerank_enabled=False)

        with (
            patch("rag.pipeline.HybridRetriever") as hybrid_class,
            patch("rag.pipeline.HttpReranker") as reranker_class,
            patch("rag.pipeline.RerankingRetriever") as wrapper_class,
        ):
            pipeline = RagPipeline(settings, generator=Mock())

            hybrid_class.assert_called_once_with(settings)
            reranker_class.assert_not_called()
            wrapper_class.assert_not_called()
            self.assertIs(pipeline.retriever, hybrid_class.return_value)

            pipeline.close()
            hybrid_class.return_value.close.assert_called_once_with()

    def test_query_rewrite_flag_builds_multi_query_retriever(self) -> None:
        settings = make_settings(
            rerank_enabled=False,
            query_rewrite_enabled=True,
        )

        with (
            patch("rag.pipeline.HybridRetriever") as hybrid_class,
            patch("rag.pipeline.create_chat_model") as chat_model_factory,
            patch("rag.pipeline.ChatQueryPlanner") as planner_class,
            patch("rag.pipeline.MultiQueryRetriever") as multi_class,
        ):
            pipeline = RagPipeline(settings, generator=Mock())

            chat_model_factory.assert_called_once_with(settings)
            planner_class.assert_called_once_with(
                chat_model_factory.return_value,
                max_queries=2,
            )
            multi_class.assert_called_once_with(
                hybrid_class.return_value,
                planner_class.return_value,
                per_query_k=5,
                max_rewrites=2,
                default_top_k=4,
            )
            self.assertIs(pipeline.retriever, multi_class.return_value)

            pipeline.close()
            multi_class.return_value.close.assert_called_once_with()

    def test_parent_child_flag_builds_parent_child_retriever(self) -> None:
        settings = make_settings(
            rerank_enabled=False,
            parent_child_enabled=True,
        )

        with (
            patch("rag.pipeline.HybridRetriever") as hybrid_class,
            patch("rag.pipeline.ParentChildRetriever") as parent_child_class,
        ):
            pipeline = RagPipeline(settings, generator=Mock())

            hybrid_class.assert_called_once_with(settings)
            parent_child_class.assert_called_once_with(
                hybrid_class.return_value,
                child_k=11,
                default_top_k=4,
            )
            self.assertIs(pipeline.retriever, parent_child_class.return_value)

            pipeline.close()
            parent_child_class.return_value.close.assert_called_once_with()

    def test_enabled_flag_builds_reranking_retriever(self) -> None:
        settings = make_settings(rerank_enabled=True)

        with (
            patch("rag.pipeline.HybridRetriever") as hybrid_class,
            patch("rag.pipeline.HttpReranker") as reranker_class,
            patch("rag.pipeline.RerankingRetriever") as wrapper_class,
        ):
            pipeline = RagPipeline(settings, generator=Mock())

            hybrid_class.assert_called_once_with(settings)
            reranker_class.assert_called_once_with(
                api_key="embedding-key",
                endpoint="https://api.example.test/v1/rerank",
                model="test-reranker",
                timeout_seconds=12.5,
            )
            wrapper_class.assert_called_once_with(
                hybrid_class.return_value,
                reranker_class.return_value,
                candidate_k=17,
                default_top_k=4,
            )
            self.assertIs(pipeline.retriever, wrapper_class.return_value)

            pipeline.close()
            wrapper_class.return_value.close.assert_called_once_with()

    def test_full_retriever_composition_orders_parent_before_reranking(self) -> None:
        settings = make_settings(
            rerank_enabled=True,
            query_rewrite_enabled=True,
            parent_child_enabled=True,
        )

        with (
            patch("rag.pipeline.HybridRetriever") as hybrid_class,
            patch("rag.pipeline.create_chat_model"),
            patch("rag.pipeline.ChatQueryPlanner") as planner_class,
            patch("rag.pipeline.MultiQueryRetriever") as multi_class,
            patch("rag.pipeline.ParentChildRetriever") as parent_child_class,
            patch("rag.pipeline.HttpReranker") as reranker_class,
            patch("rag.pipeline.RerankingRetriever") as rerank_class,
        ):
            pipeline = RagPipeline(settings, generator=Mock())

            multi_class.assert_called_once_with(
                hybrid_class.return_value,
                planner_class.return_value,
                per_query_k=5,
                max_rewrites=2,
                default_top_k=4,
            )
            parent_child_class.assert_called_once_with(
                multi_class.return_value,
                child_k=11,
                default_top_k=4,
            )
            rerank_class.assert_called_once_with(
                parent_child_class.return_value,
                reranker_class.return_value,
                candidate_k=17,
                default_top_k=4,
            )
            self.assertIs(pipeline.retriever, rerank_class.return_value)

            pipeline.close()
            rerank_class.return_value.close.assert_called_once_with()

    def test_reranker_wraps_the_combined_multi_query_candidates(self) -> None:
        settings = make_settings(
            rerank_enabled=True,
            query_rewrite_enabled=True,
        )

        with (
            patch("rag.pipeline.HybridRetriever") as hybrid_class,
            patch("rag.pipeline.create_chat_model"),
            patch("rag.pipeline.ChatQueryPlanner") as planner_class,
            patch("rag.pipeline.MultiQueryRetriever") as multi_class,
            patch("rag.pipeline.HttpReranker") as reranker_class,
            patch("rag.pipeline.RerankingRetriever") as wrapper_class,
        ):
            pipeline = RagPipeline(settings, generator=Mock())

            multi_class.assert_called_once_with(
                hybrid_class.return_value,
                planner_class.return_value,
                per_query_k=5,
                max_rewrites=2,
                default_top_k=4,
            )
            wrapper_class.assert_called_once_with(
                multi_class.return_value,
                reranker_class.return_value,
                candidate_k=17,
                default_top_k=4,
            )
            self.assertIs(pipeline.retriever, wrapper_class.return_value)

    def test_enabled_flag_accepts_explicit_endpoint_and_key(self) -> None:
        settings = make_settings(
            rerank_enabled=True,
            rerank_endpoint="https://rerank.example.test/custom",
            rerank_api_key="rerank-key",
        )

        with (
            patch("rag.pipeline.HybridRetriever"),
            patch("rag.pipeline.HttpReranker") as reranker_class,
            patch("rag.pipeline.RerankingRetriever"),
        ):
            RagPipeline(settings, generator=Mock())

            reranker_class.assert_called_once_with(
                api_key="rerank-key",
                endpoint="https://rerank.example.test/custom",
                model="test-reranker",
                timeout_seconds=12.5,
            )


if __name__ == "__main__":
    unittest.main()
