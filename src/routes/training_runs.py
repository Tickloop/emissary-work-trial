from fastapi import APIRouter, HTTPException

from src.core.db import dep_session
from src.core.gpu_provider import GPUProviderDep
from src.core.config import settings
from src.repositories import datasets_repository, training_runs_repository
from src.routes.models import MODEL_IDS
from src.schemas.training_runs import TrainingRunCreate, TrainingRunResponse

router = APIRouter()


@router.post("/", response_model=TrainingRunResponse, status_code=201)
async def create_training_run(
    body: TrainingRunCreate,
    session: dep_session,
    gpu: GPUProviderDep,
) -> TrainingRunResponse:
    if body.model_id not in MODEL_IDS:
        raise HTTPException(status_code=404, detail="Model not found")

    dataset = await datasets_repository.get(session, body.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    run = await training_runs_repository.create(session, body.model_dump())

    instance = gpu.create_instance(
        instance_type=run.instance_type,
        name=f"tr-{run.id}",
        webhook_url=settings.webhook_url,
        training_config={
            "training_job_id": str(run.id),
            "num_epochs": run.num_epochs,
            "steps_per_epoch": run.steps_per_epoch,
            "step_duration": run.step_duration,
        },
    )

    run = await training_runs_repository.update(
        session, run.id, {"gpu_instance_id": instance["id"]}
    )

    return TrainingRunResponse.model_validate(run)
