import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class TrainingRunCreate(BaseModel):
    model_id: str
    dataset_id: uuid.UUID
    instance_type: str = "A100_80G"
    num_epochs: int = 3
    steps_per_epoch: int = 10
    step_duration: float = 0.5
    fail_at_step: int | None = None


class TrainingRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    model_id: str
    dataset_id: uuid.UUID
    instance_type: str
    gpu_instance_id: str | None
    num_epochs: int
    steps_per_epoch: int
    step_duration: float
    status: str
    created_at: datetime
    updated_at: datetime


class CheckpointInfo(BaseModel):
    checkpoint_number: int
    stored_at: datetime


class TrainingRunStatusResponse(BaseModel):
    time_elapsed: float
    current_status: str
    cost: float
    train_loss: list[float]
    val_loss: list[float]
    step_loss: list[float]
    current_epoch: int | None
    current_step: int | None
    global_step: int | None
    total_steps: int | None
    total_epochs: int
    step_duration: float
    checkpoints: list[CheckpointInfo]
    error: str | None
