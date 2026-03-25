import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.training_events import TrainingEvent
from src.repositories._base_repository import BaseRepository


class TrainingEventRepository(BaseRepository[TrainingEvent]):
    def __init__(self) -> None:
        super().__init__(TrainingEvent)

    async def get_all_for_run(
        self, session: AsyncSession, training_run_id: uuid.UUID
    ) -> list[TrainingEvent]:
        result = await session.execute(
            select(TrainingEvent)
            .where(TrainingEvent.training_run_id == training_run_id)
            .order_by(TrainingEvent.event_timestamp.asc())
        )
        return list(result.scalars().all())


repository = TrainingEventRepository()
