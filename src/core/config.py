from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://postgres:password@localhost:5432/postgres"
    database_async_url: str = (
        "postgresql+psycopg://postgres:password@localhost:5432/postgres"
    )
    env: str = "local"
    debug: bool = False

    s3_endpoint: str = "localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket: str = "artifacts"
    s3_secure: bool = False

    webhook_url: str = "http://localhost:8000/webhooks/v1/training"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings from environment variables."""
    return Settings()


settings = get_settings()
