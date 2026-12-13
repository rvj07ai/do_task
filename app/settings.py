from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    do_model_access_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "do_model_access_key",
            "model_access_key",
            "DO_MODEL_ACCESS_KEY",
            "MODEL_ACCESS_KEY",
        ),
    )
    data_dir: Path = Path("data")
    config_dir: Path = Path("config")
    cache_dir: Path = Path("cache/inference")
    enable_cache: bool = False
    max_models: int = 4
    max_input_chars: int = 20000
    model_timeout_s: float = 90.0
    rate_limit_rpm: int = 30

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
