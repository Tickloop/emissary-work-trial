from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from src.core.config import settings


class Base(DeclarativeBase):
    pass


def _make_session_maker() -> async_sessionmaker[AsyncSession]:
    engine = create_async_engine(
        settings.database_async_url,
        echo=settings.debug,
        pool_pre_ping=True,
    )
    return async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)


_session_maker: async_sessionmaker[AsyncSession] | None = None


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    global _session_maker
    if _session_maker is None:
        _session_maker = _make_session_maker()
    async with _session_maker() as session:
        yield session


dep_session = Annotated[AsyncSession, Depends(get_session)]
