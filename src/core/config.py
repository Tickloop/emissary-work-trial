from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    database_url: str = "psql+psycopg://postgres:password@localhost:5432/postgres"
    database_async_url: str = "psql+asyncpg://postgres:password@localhost:5432/postgres"
    env: str = "local"
    debug: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
    

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings from environment variables."""
    return Settings()

settings = get_settings()