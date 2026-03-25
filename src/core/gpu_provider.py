from typing import Annotated, Protocol

from fastapi import Depends

from src.utils.gpu_client import GPUClient


class GPUProvider(Protocol):
    """Interface satisfied by both GPUClient and GPUCloudAPI."""

    def create_instance(
        self,
        instance_type: str,
        name: str,
        webhook_url: str,
        training_config: dict,
        num_gpus: int = 1,
    ) -> dict: ...

    def delete_instance(self, instance_id: str) -> bool: ...

    def list_instances(self) -> list[dict]: ...


_gpu_client = GPUClient()


def get_gpu_provider() -> GPUProvider:
    """Return the active GPU provisioning client.

    To switch to real GPU provisioning, replace GPUClient()
    with GPUCloudAPI() here.
    """
    return _gpu_client


GPUProviderDep = Annotated[GPUProvider, Depends(get_gpu_provider)]
