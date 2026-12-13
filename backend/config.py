from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    app_name: str = "Enterprise Document Intelligence"
    app_version: str = "1.0.0"
    debug: bool = False
    api_key_header: str = "X-API-Key"
    api_keys: list[str] = []  # Empty = no auth required

    # Storage
    upload_dir: str = "uploads"
    max_upload_size_mb: int = 50
    database_url: str = "sqlite:///./document_intelligence.db"

    # AI
    anthropic_api_key: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"
    bedrock_model_id: str = "anthropic.claude-3-sonnet-20240229-v1:0"
    default_extraction_model: str = "claude-sonnet-4-6"

    # Processing
    max_text_chars_for_ai: int = 8000
    default_chunk_size: int = 2000
    table_extraction_enabled: bool = True

    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(exist_ok=True)
        return p

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
