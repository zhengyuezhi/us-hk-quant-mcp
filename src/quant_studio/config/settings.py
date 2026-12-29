from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mcp_api_key: str = ""
    quant_cache_dir: Path = Path("./data_cache")
    quant_cache_ttl_hours: int = 12
    quant_max_retries: int = 3
    quant_retry_backoff_sec: float = 1.5
    quant_log_level: str = "INFO"
    default_risk_free_rate: float = 0.04


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.quant_cache_dir.mkdir(parents=True, exist_ok=True)
    return settings
