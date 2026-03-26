from fastapi import APIRouter

from src.core.gpu_provider import GPUProviderDep
from src.schemas.gpu_instances import GPUInstanceResponse

router = APIRouter()


@router.get("/", response_model=list[GPUInstanceResponse])
def list_gpu_instances(gpu: GPUProviderDep) -> list[dict]:
    return gpu.list_instances()
