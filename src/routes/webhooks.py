import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from src.core.db import dep_session
from src.core.gpu_provider import GPUProviderDep
from src.repositories import training_events_repository, training_runs_repository
from src.schemas.webhooks import StatusUpdateEvent, WebhookEvent

router = APIRouter()

_STATUS_MAP = {
    "Running": "running",
    "Success": "success",
    "Failed": "failed",
}


@router.post("/training", status_code=200)
async def receive_training_webhook(
    body: WebhookEvent,
    session: dep_session,
    gpu: GPUProviderDep,
) -> dict:
    # validations for uuid and checking if the job exists
    try:
        training_run_id = uuid.UUID(body.training_job_id)
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid training_job_id format")

    training_run = await training_runs_repository.get(session, training_run_id)
    if training_run is None:
        raise HTTPException(status_code=404, detail="Training run not found")

    # store all events - raw data available
    # also makes it easier to work with Postgres's JSONB
    await training_events_repository.create(
        session,
        {
            "training_run_id": training_run_id,
            "event_type": body.event,
            "payload": body.model_dump(),
            "event_timestamp": datetime.fromtimestamp(body.timestamp, tz=timezone.utc),
        },
    )
    
    # Handle status update messages here 
    # if job completes (success or failed) then delete the instance from the GPU provider
    if isinstance(body, StatusUpdateEvent):
        await training_runs_repository.update(
            session, training_run_id, {"status": _STATUS_MAP[body.status]}
        )
        if body.status in ("Success", "Failed") and training_run.gpu_instance_id:
            gpu.delete_instance(training_run.gpu_instance_id)

    return {"ok": True}
