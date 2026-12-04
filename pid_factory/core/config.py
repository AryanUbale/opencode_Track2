"""Application configuration loaded from environment variables / .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Strongly typed runtime settings (12-factor friendly)."""

    model_config = SettingsConfigDict(
        env_file=(".env",),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application -----------------------------------------------------------
    app_name: str = "P&ID Visual Task Factory"
    app_version: str = "1.0.0"
    app_env: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    log_json: bool = True
    host: str = "0.0.0.0"
    port: int = 8000

    # Paths -----------------------------------------------------------------
    artifact_root: Path = REPO_ROOT / "outputs"
    static_dir: Path = REPO_ROOT / "static"
    font_path: Path | None = None

    # Database ----------------------------------------------------------------
    use_database: bool = Field(default=False, description="Use SQLite database instead of file-based JSON store")

    # Generation limits -----------------------------------------------------
    max_worlds_per_request: int = Field(default=20, ge=1, le=200)
    max_eval_tasks: int = Field(default=100, ge=1, le=1000)

    # VLM evaluation --------------------------------------------------------
    vlm_concurrency: int = Field(default=4, ge=1, le=32)
    vlm_timeout_s: float = Field(default=90.0, gt=0, le=600)
    vlm_max_retries: int = Field(default=2, ge=0, le=5)
    offline_latency_ms: int = Field(default=250, ge=0, le=5000)

    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    gemini_model: str = "gemini-2.5-flash"
    openai_model: str = "gpt-4o-mini"
    openrouter_model: str = "google/gemini-2.5-flash"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_referer: str = "https://github.com/innodata-ai-hackathon/pid-task-factory"
    openrouter_title: str = "P&ID Visual Task Factory"

    # HTTP ------------------------------------------------------------------
    cors_origins: list[str] = Field(default_factory=list)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("log_level")
    @classmethod
    def _upper_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        level = value.upper()
        if level not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return level

    @model_validator(mode="after")
    def _resolve_paths(self) -> Settings:
        self.artifact_root = self.artifact_root.expanduser().resolve()
        self.static_dir = self.static_dir.expanduser().resolve()
        if self.font_path is not None:
            self.font_path = self.font_path.expanduser().resolve()
        return self

    # Convenience helpers ---------------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def provider_keys(self) -> dict[str, str | None]:
        """Return plaintext keys for internal use only. Never log this mapping."""
        def _value(secret: SecretStr | None) -> str | None:
            if secret is None:
                return None
            value = secret.get_secret_value().strip()
            return value or None

        return {
            "gemini": _value(self.gemini_api_key),
            "openai": _value(self.openai_api_key),
            "openrouter": _value(self.openrouter_api_key),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor for non-DI contexts (CLI, tests)."""
    return Settings()
