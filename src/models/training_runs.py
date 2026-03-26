import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from src.core.db import Base


class TrainingRun(Base):
    __tablename__ = "tbl_training_runs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)

    # this is not foreign key as we are not storing models in DB for this exercie.
    model_id: Mapped[str] = mapped_column(String(128), nullable=False)

    # References
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tbl_datasets.id"), nullable=False
    )

    # GPU config
    instance_type: Mapped[str] = mapped_column(String(64), nullable=False)
    gpu_instance_id: Mapped[str] = mapped_column(String(256), nullable=True)

    # Training hyperparams
    num_epochs: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    steps_per_epoch: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    step_duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)

    # Status lifecycle: provisioning | running | success | failed
    status: Mapped[str] = mapped_column(
        String(64), nullable=False, default="provisioning"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
