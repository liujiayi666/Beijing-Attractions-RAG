from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = APP_ROOT.parents[1]


class LangxRagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(
            REPOSITORY_ROOT / ".env",
            APP_ROOT / ".env",
        ),
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    siliconflow_api_key: SecretStr
    siliconflow_base_url: str
    embedding_model: str
    siliconflow_chat_model: str

    default_top_k: int = Field(default=5, ge=1)
    context_max_chars: int = Field(default=6000, gt=0)
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    qdrant_path: Path = APP_ROOT / ".qdrant" / "data"

    @property
    def repository_root(self) -> Path:
        return REPOSITORY_ROOT
