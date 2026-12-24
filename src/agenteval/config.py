from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = _SOURCE_ROOT if (_SOURCE_ROOT / "pyproject.toml").exists() else Path.cwd()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    openai_api_key: str = ""
    chat_model: str = "gpt-4.1-mini"
    judge_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    collection: str = "agenteval_docs"
    docs_dir: str = "docs"

    @field_validator("docs_dir")
    @classmethod
    def _resolve_docs_dir(cls, v: str) -> str:
        p = Path(v)
        return str(p if p.is_absolute() else PROJECT_ROOT / p)

    tavily_api_key: str = ""

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    max_revisions: int = 2
    checkpoint_db: str = ""
    top_k: int = 5
    eval_threshold: float = 0.75

    app_version: str = "dev"
    api_keys: str = ""
    admin_api_key: str = ""
    rate_limit_per_minute: int = 30
    ops_db: str = "data/ops.sqlite"
    online_eval_threshold: float = 0.7
    alert_webhook_url: str = ""

    price_input_per_m: float = 0.40
    price_output_per_m: float = 1.60


@lru_cache
def get_settings() -> Settings:
    return Settings()
