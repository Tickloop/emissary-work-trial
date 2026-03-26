import uuid
from unittest.mock import MagicMock

import pytest
from httpx import AsyncClient

from main import app
from src.core.gpu_provider import get_gpu_provider


async def _create_dataset(client: AsyncClient) -> str:
    response = await client.post(
        "/api/v1/datasets/",
        data={"name": "test-dataset", "category": "train"},
        files={"file": ("train.jsonl", b'{"prompt":"a","completion":"b"}\n', "text/plain")},
    )
    assert response.status_code == 201
    return response.json()["id"]


@pytest.fixture(autouse=True)
def mock_gpu():
    mock = MagicMock()
    mock.create_instance.return_value = {"id": "mock-gpu-123"}
    app.dependency_overrides[get_gpu_provider] = lambda: mock
    yield mock
    app.dependency_overrides.pop(get_gpu_provider, None)


@pytest.mark.asyncio
async def test_create_training_run(client: AsyncClient) -> None:
    dataset_id = await _create_dataset(client)

    response = await client.post(
        "/api/v1/training-runs/",
        json={
            "model_id": "qwen-2.5-7b",
            "dataset_id": dataset_id,
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["model_id"] == "qwen-2.5-7b"
    assert body["dataset_id"] == dataset_id
    assert body["status"] == "provisioning"
    assert body["gpu_instance_id"] == "mock-gpu-123"
    assert body["instance_type"] == "A100_80G"
    assert body["num_epochs"] == 3
    assert body["steps_per_epoch"] == 10
    assert body["step_duration"] == 0.5
    assert "id" in body


@pytest.mark.asyncio
async def test_create_training_run_custom_params(client: AsyncClient) -> None:
    dataset_id = await _create_dataset(client)

    response = await client.post(
        "/api/v1/training-runs/",
        json={
            "model_id": "llama-3.1-70b",
            "dataset_id": dataset_id,
            "instance_type": "H100",
            "num_epochs": 5,
            "steps_per_epoch": 20,
            "step_duration": 1.0,
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["instance_type"] == "H100"
    assert body["num_epochs"] == 5
    assert body["steps_per_epoch"] == 20
    assert body["step_duration"] == 1.0


@pytest.mark.asyncio
async def test_create_training_run_invalid_model(client: AsyncClient) -> None:
    dataset_id = await _create_dataset(client)

    response = await client.post(
        "/api/v1/training-runs/",
        json={"model_id": "nonexistent-model", "dataset_id": dataset_id},
    )
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_create_training_run_invalid_dataset(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/training-runs/",
        json={"model_id": "qwen-2.5-7b", "dataset_id": str(uuid.uuid4())},
    )
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_create_training_run_missing_fields(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/training-runs/",
        json={"model_id": "qwen-2.5-7b"},
    )
    assert response.status_code == 422
