import uuid

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_list_datasets(client: AsyncClient) -> None:
    for name in ("ds-1", "ds-2"):
        await client.post(
            "/api/v1/datasets/",
            data={"name": name, "category": "train"},
            files={"file": ("f.jsonl", b"data", "text/plain")},
        )

    response = await client.get("/api/v1/datasets/")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2
    assert {d["name"] for d in body} == {"ds-1", "ds-2"}


@pytest.mark.asyncio
async def test_create_dataset(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/datasets/",
        data={"name": "my-dataset", "category": "train"},
        files={"file": ("train.jsonl", b'{"prompt":"a","completion":"b"}\n', "text/plain")},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "my-dataset"
    assert body["category"] == "train"
    assert "id" in body
    assert "loc" in body


@pytest.mark.asyncio
async def test_get_dataset(client: AsyncClient) -> None:
    create = await client.post(
        "/api/v1/datasets/",
        data={"name": "get-test", "category": "val"},
        files={"file": ("val.jsonl", b"data", "text/plain")},
    )
    assert create.status_code == 201
    dataset_id = create.json()["id"]

    response = await client.get(f"/api/v1/datasets/{dataset_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == dataset_id
    assert body["name"] == "get-test"
    assert body["category"] == "val"


@pytest.mark.asyncio
async def test_get_dataset_not_found(client: AsyncClient) -> None:
    response = await client.get(f"/api/v1/datasets/{uuid.uuid4()}")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_download_dataset(client: AsyncClient) -> None:
    create = await client.post(
        "/api/v1/datasets/",
        data={"name": "download-test", "category": "test"},
        files={"file": ("test.jsonl", b"file content", "text/plain")},
    )
    assert create.status_code == 201
    dataset_id = create.json()["id"]

    response = await client.get(f"/api/v1/datasets/{dataset_id}/download")
    assert response.status_code == 200
    assert "Content-Disposition" in response.headers
    assert "attachment" in response.headers["Content-Disposition"]
    assert response.content == b"file content"
