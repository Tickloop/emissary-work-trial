from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


class CheckpointMetrics(BaseModel):
    train_loss: float
    eval_loss: float


class StatusUpdateEvent(BaseModel):
    event: Literal["training_job.status_update"]
    training_job_id: str
    status: Literal["Running", "Success", "Failed"]
    error: str | None = None
    timestamp: int


class ProgressUpdateEvent(BaseModel):
    event: Literal["training_job.progress_update"]
    training_job_id: str
    epoch: int
    total_epochs: int
    step: int
    total_steps: int
    global_step: int
    loss: float
    timestamp: int


class CheckpointSavedEvent(BaseModel):
    event: Literal["training_job.checkpoint_saved"]
    training_job_id: str
    checkpoint_number: int
    metrics: CheckpointMetrics
    timestamp: int


WebhookEvent = Annotated[
    Union[StatusUpdateEvent, ProgressUpdateEvent, CheckpointSavedEvent],
    Field(discriminator="event"),
]
