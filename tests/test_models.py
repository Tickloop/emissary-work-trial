import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_list_models(client: AsyncClient) -> None:
    response = await client.get("/api/v1/models/")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 11
    for model in body:
        assert "id" in model
        assert "name" in model
        assert "family" in model
        assert "size" in model


@pytest.mark.asyncio
async def test_list_models_families(client: AsyncClient) -> None:
    response = await client.get("/api/v1/models/")
    assert response.status_code == 200
    families = {m["family"] for m in response.json()}
    assert families == {"qwen", "llama", "phi", "olmo", "deepseek"}
