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


async def _create_run(client: AsyncClient, instance_type: str = "A100_80G") -> str:
    dataset_id = await _create_dataset(client)
    response = await client.post(
        "/api/v1/training-runs/",
        json={
            "model_id": "qwen-2.5-7b",
            "dataset_id": dataset_id,
            "instance_type": instance_type,
            "num_epochs": 3,
            "steps_per_epoch": 10,
            "step_duration": 0.5,
        },
    )
    assert response.status_code == 201
    return response.json()["id"]


async def _post_webhook(client: AsyncClient, payload: dict) -> None:
    resp = await client.post("/webhooks/v1/training", json=payload)
    assert resp.status_code == 200


@pytest.fixture(autouse=True)
def mock_gpu():
    mock = MagicMock()
    mock.create_instance.return_value = {"id": "mock-gpu-123"}
    app.dependency_overrides[get_gpu_provider] = lambda: mock
    yield mock
    app.dependency_overrides.pop(get_gpu_provider, None)


@pytest.mark.asyncio
async def test_get_status_not_found(client: AsyncClient) -> None:
    response = await client.get(f"/api/v1/training-runs/{uuid.uuid4()}/status")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_get_status_no_events(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    response = await client.get(f"/api/v1/training-runs/{run_id}/status")
    assert response.status_code == 200
    body = response.json()

    assert body["train_loss"] == []
    assert body["val_loss"] == []
    assert body["current_epoch"] is None
    assert body["current_step"] is None
    assert body["total_steps"] is None
    assert body["time_elapsed"] >= 0
    assert body["current_status"] == "provisioning"


@pytest.mark.asyncio
async def test_get_status_after_progress_event(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    await _post_webhook(client, {
        "event": "training_job.progress_update",
        "training_job_id": run_id,
        "epoch": 1,
        "total_epochs": 3,
        "step": 5,
        "total_steps": 10,
        "global_step": 5,
        "loss": 2.1,
        "timestamp": int(time.time()),
    })

    response = await client.get(f"/api/v1/training-runs/{run_id}/status")
    assert response.status_code == 200
    body = response.json()

    assert body["current_epoch"] == 1
    assert body["current_step"] == 5
    assert body["total_steps"] == 10


@pytest.mark.asyncio
async def test_get_status_after_checkpoint(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    await _post_webhook(client, {
        "event": "training_job.checkpoint_saved",
        "training_job_id": run_id,
        "checkpoint_number": 1,
        "metrics": {"train_loss": 1.8, "eval_loss": 2.0},
        "timestamp": int(time.time()),
    })

    response = await client.get(f"/api/v1/training-runs/{run_id}/status")
    body = response.json()

    assert len(body["train_loss"]) == 1
    assert body["train_loss"][0] == pytest.approx(1.8)
    assert len(body["val_loss"]) == 1
    assert body["val_loss"][0] == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_get_status_multiple_checkpoints(client: AsyncClient) -> None:
    run_id = await _create_run(client)
    now = int(time.time())

    for i, (tl, el) in enumerate([(2.0, 2.2), (1.5, 1.7), (1.0, 1.2)], start=1):
        await _post_webhook(client, {
            "event": "training_job.checkpoint_saved",
            "training_job_id": run_id,
            "checkpoint_number": i,
            "metrics": {"train_loss": tl, "eval_loss": el},
            "timestamp": now + i,
        })

    response = await client.get(f"/api/v1/training-runs/{run_id}/status")
    body = response.json()

    assert len(body["train_loss"]) == 3
    assert len(body["val_loss"]) == 3
    assert body["train_loss"] == pytest.approx([2.0, 1.5, 1.0])
    assert body["val_loss"] == pytest.approx([2.2, 1.7, 1.2])


@pytest.mark.asyncio
async def test_get_status_cost_calculation(client: AsyncClient) -> None:
    run_id = await _create_run(client, instance_type="A10")

    response = await client.get(f"/api/v1/training-runs/{run_id}/status")
    body = response.json()

    # A10 is $0.50/hr; cost should be >= 0 and proportional to time_elapsed
    assert body["cost"] >= 0
    expected_cost = body["time_elapsed"] / 3600 * 0.50
    assert body["cost"] == pytest.approx(expected_cost, abs=0.001)


@pytest.mark.asyncio
async def test_get_status_completed_time_elapsed(client: AsyncClient) -> None:
    run_id = await _create_run(client)

    await _post_webhook(client, {
        "event": "training_job.status_update",
        "training_job_id": run_id,
        "status": "Success",
        "timestamp": int(time.time()),
    })

    response = await client.get(f"/api/v1/training-runs/{run_id}/status")
    body = response.json()

    assert body["current_status"] == "success"
    assert body["time_elapsed"] >= 0


@pytest.mark.asyncio
async def test_get_status_total_epochs(client: AsyncClient) -> None:
    dataset_id = await _create_dataset(client)
    response = await client.post(
        "/api/v1/training-runs/",
        json={
            "model_id": "qwen-2.5-7b",
            "dataset_id": dataset_id,
            "num_epochs": 5,
            "steps_per_epoch": 20,
            "step_duration": 1.0,
        },
    )
    run_id = response.json()["id"]

    status_resp = await client.get(f"/api/v1/training-runs/{run_id}/status")
    body = status_resp.json()

    assert body["total_epochs"] == 5
    assert body["step_duration"] == pytest.approx(1.0)
