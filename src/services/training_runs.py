from datetime import datetime, timezone

from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.gpu_provider import GPUProvider
from src.models.training_events import TrainingEvent
from src.models.training_runs import TrainingRun
from src.repositories import datasets_repository, training_runs_repository
from src.routes.models import MODEL_IDS
from src.schemas.training_runs import CheckpointInfo, TrainingRunCreate, TrainingRunStatusResponse

_GPU_COSTS: dict[str, float] = {
    "A10": 0.50,
    "A100_80G": 2.00,
    "H100": 3.50,
}

_STATUS_MAP: dict[str, str] = {
    "Running": "running",
    "Success": "success",
    "Failed": "failed",
}


async def create_training_run(
    body: TrainingRunCreate,
    session: AsyncSession,
    gpu: GPUProvider,
    webhook_url: str,
) -> TrainingRun:
    if body.model_id not in MODEL_IDS:
        raise HTTPException(status_code=404, detail="Model not found")

    dataset = await datasets_repository.get(session, body.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    run = await training_runs_repository.create(
        session, body.model_dump(exclude={"fail_at_step"})
    )

    training_config: dict = {
        "training_job_id": str(run.id),
        "num_epochs": run.num_epochs,
        "steps_per_epoch": run.steps_per_epoch,
        "step_duration": run.step_duration,
    }
    if body.fail_at_step is not None:
        training_config["fail_at_step"] = body.fail_at_step

    instance = gpu.create_instance(
        instance_type=run.instance_type,
        name=f"tr-{run.id}",
        webhook_url=webhook_url,
        training_config=training_config,
    )
    run_id = run.id
    run = await training_runs_repository.update(
        session, run_id, {"gpu_instance_id": instance["id"]}
    )
    if not run:
        raise HTTPException(
            status_code=404, detail=f"Run with id: {run_id} not found for update"
        )

    return run


def get_training_run_status(
    training_run: TrainingRun,
    events: list[TrainingEvent],
) -> TrainingRunStatusResponse:
    now = datetime.now(timezone.utc)
    terminal = training_run.status in ("success", "failed")

    # find time elapsed in seconds
    if terminal:
        time_elapsed = (
            training_run.updated_at - training_run.created_at
        ).total_seconds()
    else:
        created_at = training_run.created_at
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        time_elapsed = (now - created_at).total_seconds()

    # calculate the cost based on time elapsed
    cost_per_hour = _GPU_COSTS.get(training_run.instance_type, 0.0)
    cost = round(cost_per_hour * time_elapsed / 3600, 4)

    train_loss: list[float] = []
    val_loss: list[float] = []
    step_loss: list[float] = []
    checkpoints: list[CheckpointInfo] = []
    current_epoch: int | None = None
    current_step: int | None = None
    global_step: int | None = None
    total_steps: int | None = None
    error: str | None = None

    for event in events:
        payload = event.payload
        event_type = event.event_type

        if event_type == "training_job.progress_update":
            current_epoch = payload.get("epoch")
            current_step = payload.get("step")
            total_steps = payload.get("total_steps")
            global_step = payload.get("global_step")
            step_loss.append(payload.get("loss", 0.0))

        elif event_type == "training_job.checkpoint_saved":
            metrics = payload.get("metrics", {})
            train_loss.append(metrics.get("train_loss", 0.0))
            val_loss.append(metrics.get("eval_loss", 0.0))
            checkpoints.append(
                CheckpointInfo(
                    checkpoint_number=payload.get("checkpoint_number"),
                    stored_at=event.event_timestamp,
                )
            )

        elif event_type == "training_job.status_update":
            if payload.get("status") == "Failed":
                error = payload.get("error")

    return TrainingRunStatusResponse(
        time_elapsed=time_elapsed,
        current_status=training_run.status,
        cost=cost,
        train_loss=train_loss,
        val_loss=val_loss,
        step_loss=step_loss,
        current_epoch=current_epoch,
        current_step=current_step,
        global_step=global_step,
        total_steps=total_steps,
        total_epochs=training_run.num_epochs,
        step_duration=training_run.step_duration,
        checkpoints=checkpoints,
        error=error,
    )


def stop_training_run(
    training_run: TrainingRun,
    gpu: GPUProvider,
) -> None:
    if training_run.gpu_instance_id:
        gpu.delete_instance(training_run.gpu_instance_id)
