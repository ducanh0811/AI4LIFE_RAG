"""Benchmark controls share the existing data directory, broker and artifacts."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class BenchmarkSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts/ingestion")
    celery_broker_url: str = "redis://localhost:6379/0"
    benchmark_redis_url: str | None = None
    benchmark_namespace: str = Field(default="ai4life:benchmarks", pattern=r"^[A-Za-z0-9:_-]{1,120}$")
    benchmark_concurrency: int = Field(default=1, ge=1, le=4)
    benchmark_lease_seconds: int = Field(default=600, ge=1)
    benchmark_heartbeat_seconds: float = Field(default=30, gt=0)
    benchmark_case_timeout_seconds: float = Field(default=300, gt=0)
    benchmark_judge_base_url: str | None = None
    benchmark_judge_model: str | None = None
    benchmark_judge_api_key: str | None = None
    deepseek_api_key: str | None = None

    @property
    def root(self):
        return self.artifacts_dir / "benchmarks"

    @property
    def redis_url(self):
        return self.benchmark_redis_url or self.celery_broker_url

    @property
    def mistral_judge_model(self) -> str:
        return (self.benchmark_judge_model or "").strip() or "mistral-small-latest"

        using_default_model = not self.benchmark_judge_model and not self.benchmark_judge_base_url
        enable_thinking = (
            False if using_default_model and getattr(defaults, "llm_disable_thinking", False) else None
        )
        return JsonLLMConfig(
            self.benchmark_judge_base_url or defaults.llm_base_url,
            self.benchmark_judge_api_key or defaults.llm_api_key,
            self.benchmark_judge_model or defaults.llm_model,
            defaults.llm_timeout_seconds,
            defaults.llm_max_tokens,
            enable_thinking=enable_thinking,
        )
