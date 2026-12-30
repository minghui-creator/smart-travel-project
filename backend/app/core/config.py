from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
RUNTIME_DIR = BACKEND_DIR / ".runtime"
DATA_DIR = BACKEND_DIR / "data"


class Settings(BaseSettings):
    """Centralized configuration loaded from .env or environment variables."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Smart Travel Agent"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # LLM settings (OpenAI-compatible endpoint: DeepSeek primary + Qwen fast + GLM judge)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.siliconflow.cn/v1"
    llm_model: str = "deepseek-ai/DeepSeek-V4.1-Flash"
    llm_fast_model: str = "Qwen/Qwen3.6-35B-A3B"
    eval_judge_model: str = "Pro/moonshotai/Kimi-K2.6"
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 120.0

    llm_input_price_per_1m: float = 0.35
    llm_output_price_per_1m: float = 0.70

    # Embedding & bge-reranker-v2-m3
    embedding_provider: Literal["auto", "api", "local", "hash"] = "auto"
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    reranker_provider: Literal["auto", "api", "local", "lexical"] = "auto"
    reranker_api_key: str = ""
    reranker_base_url: str = "https://api.siliconflow.cn/v1"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # MCP External Tools
    amap_api_key: str = ""
    amap_qps_limit: int = 3
    mcp_tool_timeout_seconds: float = 8.0
    mcp_max_retries: int = 2
    mcp_server_url: str = ""

    # Storage & Cache
    storage_mode: Literal["auto", "postgres", "local"] = "auto"
    postgres_dsn: str = "postgresql://travel:travel_secret@localhost:5432/smart_travel"
    redis_url: str = "redis://localhost:6379/0"

    cache_ttl_poi_seconds: int = 86400
    cache_ttl_route_seconds: int = 43200
    cache_ttl_weather_seconds: int = 3600
    cache_ttl_ticket_seconds: int = 1800
    idempotency_ttl_seconds: int = 600

    max_validation_retries: int = Field(default=2, ge=0, le=5)

    # Langfuse (optional)
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key

    @property
    def effective_reranker_api_key(self) -> str:
        return self.reranker_api_key or self.llm_api_key

    @property
    def has_llm_key(self) -> bool:
        return bool(self.llm_api_key and not self.llm_api_key.startswith("your_"))

    @property
    def has_amap_key(self) -> bool:
        return bool(self.amap_api_key and not self.amap_api_key.startswith("your_"))


def should_trust_proxy_env(url: str) -> bool:
    """Bypass Windows system HTTP proxy for domestic (.cn / amap.com) and local endpoints."""
    lowered = url.lower()
    if any(h in lowered for h in (".cn/", ".cn:", "amap.com", "127.0.0.1", "localhost")):
        return False
    return True


settings = Settings()
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
