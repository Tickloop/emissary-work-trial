import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from src.core.db import dep_session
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
) -> dict:
    try:
        training_run_id = uuid.UUID(body.training_job_id)
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid training_job_id format")

    training_run = await training_runs_repository.get(session, training_run_id)
    if training_run is None:
        raise HTTPException(status_code=404, detail="Training run not found")

    await training_events_repository.create(
        session,
        {
            "training_run_id": training_run_id,
            "event_type": body.event,
            "payload": body.model_dump(),
            "event_timestamp": datetime.fromtimestamp(body.timestamp, tz=timezone.utc),
        },
    )

    if isinstance(body, StatusUpdateEvent):
        await training_runs_repository.update(
            session, training_run_id, {"status": _STATUS_MAP[body.status]}
        )

    return {"ok": True}
