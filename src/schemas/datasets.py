import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict


class DatasetCategory(str, Enum):
    train = "train"
    test = "test"
    val = "val"


class DatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    category: DatasetCategory
    loc: str
    created_at: datetime
    updated_at: datetime
