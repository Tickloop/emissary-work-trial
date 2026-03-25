from typing import Annotated, Protocol

from fastapi import Depends

from src.utils.gpu_client import GPUClient


class GPUProvider(Protocol):
    """Interface satisfied by both GPUClient (Step 1) and GPUCloudAPI (Step 2)."""

    def create_instance(
        self,
        instance_type: str,
        name: str,
        webhook_url: str,
        training_config: dict,
        num_gpus: int = 1,
    ) -> dict: ...

    def delete_instance(self, instance_id: str) -> bool: ...


def get_gpu_provider() -> GPUProvider:
    """Return the active GPU provisioning client.

    To switch to real GPU provisioning (Step 2), replace GPUClient()
    with GPUCloudAPI() here.
    """
    return GPUClient()


GPUProviderDep = Annotated[GPUProvider, Depends(get_gpu_provider)]
