from pydantic import BaseModel


class ModelResponse(BaseModel):
    id: str
    name: str
    family: str
    size: str
