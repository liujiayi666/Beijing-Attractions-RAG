from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    project_root: Path = PROJECT_ROOT

    siliconflow_api_key: SecretStr
    siliconflow_base_url: str
    embedding_model: str
    siliconflow_chat_model: str

    default_top_k: int = Field(default=5, ge=1)
    context_max_chars: int = Field(default=6000, gt=0)
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    rerank_enabled: bool = False
    rerank_endpoint: str | None = None
    rerank_api_key: SecretStr | None = None
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_candidate_k: int = Field(default=20, gt=0)
    rerank_timeout_seconds: float = Field(default=30.0, gt=0)

    query_rewrite_enabled: bool = False
    query_rewrite_max_queries: int = Field(default=2, ge=0)
    query_rewrite_per_query_k: int = Field(default=5, gt=0)

    parent_child_enabled: bool = False
    parent_child_candidate_k: int = Field(default=20, gt=0)

    ragas_judge_model: str = "deepseek-ai/DeepSeek-V4-Flash"
    ragas_embedding_model: str = "Qwen/Qwen3-VL-Embedding-8B"
    ragas_strictness: int = Field(default=3, ge=1)
    ragas_judge_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    ragas_max_concurrency: int = Field(default=3, ge=1)
    @property
    def qdrant_path(self) -> Path:
        return self.project_root / ".qdrant" / "data"

    @property
    def manifest_dir(self) -> Path:
        return self.project_root / ".qdrant" / "manifests"
