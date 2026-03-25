import uuid

from fastapi import APIRouter, HTTPException

from src.core.config import settings
from src.core.db import dep_session
from src.core.gpu_provider import GPUProviderDep
from src.repositories import training_events_repository, training_runs_repository
from src.schemas.training_runs import TrainingRunCreate, TrainingRunResponse, TrainingRunStatusResponse
from src.services.training_runs import create_training_run, get_training_run_status, stop_training_run

router = APIRouter()


@router.get("/", response_model=list[TrainingRunResponse])
async def list_training_runs_endpoint(
    skip: int = 0,
    limit: int = 100,
    session: dep_session = ...,
) -> list[TrainingRunResponse]:
    runs = await training_runs_repository.get_all(session, skip=skip, limit=limit)
    return [TrainingRunResponse.model_validate(run) for run in runs]


@router.post("/", response_model=TrainingRunResponse, status_code=201)
async def create_training_run_endpoint(
    body: TrainingRunCreate,
    session: dep_session,
    gpu: GPUProviderDep,
) -> TrainingRunResponse:
    run = await create_training_run(body, session, gpu, settings.webhook_url)
    return TrainingRunResponse.model_validate(run)


@router.get("/{id}/status", response_model=TrainingRunStatusResponse)
async def get_training_run_status_endpoint(
    id: uuid.UUID,
    session: dep_session,
) -> TrainingRunStatusResponse:
    training_run = await training_runs_repository.get(session, id)
    if training_run is None:
        raise HTTPException(status_code=404, detail="Training run not found")

    events = await training_events_repository.get_all_for_run(session, id)
    return get_training_run_status(training_run, events)


@router.post("/{id}/stop", status_code=204)
async def stop_training_run_endpoint(
    id: uuid.UUID,
    session: dep_session,
    gpu: GPUProviderDep,
) -> None:
    training_run = await training_runs_repository.get(session, id)
    if training_run is None:
        raise HTTPException(status_code=404, detail="Training run not found")

    if training_run.status not in ["provisioning", "running", "queued"]:
        raise HTTPException(status_code=400, detail="Training run is not running or queued")
    
    stop_training_run(training_run, gpu)
    await training_runs_repository.update(session, id, {"status": "stopped"})