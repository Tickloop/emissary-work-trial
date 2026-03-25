import time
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


async def _create_run(client: AsyncClient) -> str:
    dataset_id = await _create_dataset(client)
    response = await client.post(
        "/api/v1/training-runs/",
        json={"model_id": "qwen-2.5-7b", "dataset_id": dataset_id},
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
async def test_receive_status_update_running(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    response = await client.post(
        "/webhooks/v1/training",
        json={
            "event": "training_job.status_update",
            "training_job_id": run_id,
            "status": "Running",
            "timestamp": int(time.time()),
        },
    )
    assert response.status_code == 200
    assert response.json() == {"ok": True}

    # Verify status was updated
    status_resp = await client.get(f"/api/v1/training-runs/{run_id}/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["current_status"] == "running"


@pytest.mark.asyncio
async def test_receive_status_update_success(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    response = await client.post(
        "/webhooks/v1/training",
        json={
            "event": "training_job.status_update",
            "training_job_id": run_id,
            "status": "Success",
            "timestamp": int(time.time()),
        },
    )
    assert response.status_code == 200

    status_resp = await client.get(f"/api/v1/training-runs/{run_id}/status")
    assert status_resp.json()["current_status"] == "success"


@pytest.mark.asyncio
async def test_receive_status_update_failed(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    response = await client.post(
        "/webhooks/v1/training",
        json={
            "event": "training_job.status_update",
            "training_job_id": run_id,
            "status": "Failed",
            "error": "CUDA out of memory",
            "timestamp": int(time.time()),
        },
    )
    assert response.status_code == 200

    status_resp = await client.get(f"/api/v1/training-runs/{run_id}/status")
    assert status_resp.json()["current_status"] == "failed"


@pytest.mark.asyncio
async def test_receive_progress_update(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    response = await client.post(
        "/webhooks/v1/training",
        json={
            "event": "training_job.progress_update",
            "training_job_id": run_id,
            "epoch": 1,
            "total_epochs": 3,
            "step": 5,
            "total_steps": 10,
            "global_step": 5,
            "loss": 1.234,
            "timestamp": int(time.time()),
        },
    )
    assert response.status_code == 200
    assert response.json() == {"ok": True}

    # Verify event was stored (visible via status endpoint)
    status_resp = await client.get(f"/api/v1/training-runs/{run_id}/status")
    body = status_resp.json()
    assert body["current_epoch"] == 1
    assert body["current_step"] == 5
    assert body["total_steps"] == 10


@pytest.mark.asyncio
async def test_receive_checkpoint_saved(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    response = await client.post(
        "/webhooks/v1/training",
        json={
            "event": "training_job.checkpoint_saved",
            "training_job_id": run_id,
            "checkpoint_number": 1,
            "metrics": {"train_loss": 1.5, "eval_loss": 1.7},
            "timestamp": int(time.time()),
        },
    )
    assert response.status_code == 200
    assert response.json() == {"ok": True}

    # Verify checkpoint appears in loss lists
    status_resp = await client.get(f"/api/v1/training-runs/{run_id}/status")
    body = status_resp.json()
    assert body["train_loss"] == [1.5]
    assert body["val_loss"] == [1.7]


@pytest.mark.asyncio
async def test_webhook_unknown_training_run(client: AsyncClient) -> None:
    response = await client.post(
        "/webhooks/v1/training",
        json={
            "event": "training_job.status_update",
            "training_job_id": str(uuid.uuid4()),
            "status": "Running",
            "timestamp": int(time.time()),
        },
    )
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_webhook_invalid_event_type(client: AsyncClient) -> None:
    response = await client.post(
        "/webhooks/v1/training",
        json={
            "event": "unknown.event_type",
            "training_job_id": str(uuid.uuid4()),
            "timestamp": int(time.time()),
        },
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_webhook_missing_fields(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    # status_update missing required "status" field
    response = await client.post(
        "/webhooks/v1/training",
        json={
            "event": "training_job.status_update",
            "training_job_id": run_id,
            "timestamp": int(time.time()),
        },
    )
    assert response.status_code == 422
