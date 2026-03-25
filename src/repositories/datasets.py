from src.repositories._base_repository import BaseRepository
from src.models import Dataset


class DatasetRepository(BaseRepository[Dataset]):
    """Repository for managing datasets in the database."""

    def __init__(self) -> None:
        super().__init__(Dataset)


repository = DatasetRepository()
