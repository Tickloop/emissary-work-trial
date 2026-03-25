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
