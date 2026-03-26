import io
from collections.abc import AsyncGenerator
from unittest.mock import MagicMock, patch

import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.db import Base, get_session
from main import app

TEST_DB_URL = "sqlite+aiosqlite:///:memory:"


@pytest_asyncio.fixture
async def session() -> AsyncGenerator[AsyncSession, None]:
    engine = create_async_engine(TEST_DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    async with session_maker() as s:
        yield s

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def client(session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    app.dependency_overrides[get_session] = lambda: session

    # Patch S3 client
    mock_s3 = MagicMock()
    mock_s3.bucket_exists.return_value = True

    def fake_get_object(bucket, key):
        resp = MagicMock()
        resp.read.return_value = b"file content"
        resp.headers = {"Content-Type": "text/plain"}
        resp.close = MagicMock()
        resp.release_conn = MagicMock()
        return resp

    mock_s3.get_object.side_effect = fake_get_object

    with (
        patch("src.core.s3.get_s3_client", return_value=mock_s3),
        patch("src.routes.datasets.upload_file") as mock_upload,
        patch("src.routes.datasets.download_file") as mock_download,
    ):
        mock_upload.side_effect = lambda key, *a, **kw: key
        mock_download.return_value = (io.BytesIO(b"file content"), 12, "text/plain")

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as c:
            yield c

    app.dependency_overrides.clear()
