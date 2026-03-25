from src.repositories._base_repository import BaseRepository
from src.models.training_runs import TrainingRun


class TrainingRunRepository(BaseRepository[TrainingRun]):
    """Repository for managing training runs in the database."""

    def __init__(self) -> None:
        super().__init__(TrainingRun)


repository = TrainingRunRepository()
