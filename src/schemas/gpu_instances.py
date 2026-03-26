from pydantic import BaseModel


class GPUInstanceResponse(BaseModel):
    id: str
    name: str
    status: str
    instance_type: str
    num_gpus: int
    cost_per_hour: float
    created_at: int
    cloud_provider: str
    region: str
