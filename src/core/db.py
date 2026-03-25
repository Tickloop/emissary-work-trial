from collections.abc import AsyncGenerator

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker, AsyncEngine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase

from src.core.config import settings


class Base(DeclarativeBase):
    pass


def get_sync_engine() -> Engine:
    """Create a synchronous SQLAlchemy engine."""
    return create_engine(
        settings.database_url,
        echo=settings.debug,
        pool_pre_ping=True,
    )


def get_async_engine() -> AsyncEngine:
    """Create an asynchronous SQLAlchemy engine."""
    return create_async_engine(
        settings.database_async_url,
        echo=settings.debug,
        pool_pre_ping=True,
    )


# Module-level engine instances
sync_engine = get_sync_engine()
async_engine = get_async_engine()

AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
