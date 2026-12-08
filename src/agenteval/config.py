from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    chat_model: str = "gpt-4.1-mini"
    judge_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    qdrant_url: str = "http://localhost:6333"
    collection: str = "agenteval_docs"
    docs_dir: str = "docs"

    tavily_api_key: str = ""

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    max_revisions: int = 2
    top_k: int = 5
    eval_threshold: float = 0.75

    # USD per 1M tokens, used for cost estimates. Check current OpenAI pricing.
    price_input_per_m: float = 0.40
    price_output_per_m: float = 1.60


@lru_cache
def get_settings() -> Settings:
    return Settings()