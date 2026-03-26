"""
Real GPU Cloud API Client (Step 2)
=====================================
Real GPU cloud provisioning client (Step 2).

Wraps the Shadeform GPU cloud REST API (https://api.shadeform.ai/v1).
Creates REAL GPU instances that cost real money — ensure terminate_instance()
is always called when training is done.

Required environment variables:
    GPU_CLOUD_API_KEY     — Shadeform API key
    GPU_CLOUD_SSH_KEY_ID  — SSH key ID registered with Shadeform

The startup script is passed as a base64-encoded bash script via create_instance().
Your service must be publicly reachable for webhook callbacks (e.g. via ngrok).

To enable Step 2, replace GPUClient with GPUCloudAPI in src/core/gpu_provider.py.

Usage:
    from src.utils.gpu_cloud_api import GPUCloudAPI

    api = GPUCloudAPI()  # reads GPU_CLOUD_API_KEY and GPU_CLOUD_SSH_KEY_ID from env

    # Find an available GPU instance
    provider, region, os_name, instance_type = api.find_available_instance("A100_80G", num_gpus=1)

    # Create instance with a startup script
    instance_id = api.create_instance(
        cloud=provider,
        region=region,
        instance_type=instance_type,
        os=os_name,
        name="tr-abc123",
        base64_script="<your base64-encoded bash script>",
    )

    # Check status
    info = api.get_instance_info(instance_id)
    # info["status"]: "pending" | "active" | "deleted"

    # Terminate when done
    api.terminate_instance(instance_id)

IMPORTANT:
    - Instances cost money! Always terminate when done.
    - The startup script runs automatically when the instance boots.
    - Your startup script must send webhooks back to YOUR service.
    - Your service must be reachable from the public internet (e.g. via ngrok).

Environment variables required:
    GPU_CLOUD_API_KEY     - Your GPU cloud API key
    GPU_CLOUD_SSH_KEY_ID  - SSH key ID registered with the provider
"""

import os
from typing import Optional

import requests


class GPUCloudAPI:
    """Thin wrapper around the GPU cloud REST API."""

    BASE_URL = "https://api.shadeform.ai/v1"

    # Providers known to have issues — skip during instance selection
    AVOID_PROVIDERS = ["latitude", "vultr"]

    def __init__(
        self,
        api_key: Optional[str] = None,
        ssh_key_id: Optional[str] = None,
    ):
        self._api_key = api_key or os.environ.get("GPU_CLOUD_API_KEY", "")
        self._ssh_key_id = ssh_key_id or os.environ.get("GPU_CLOUD_SSH_KEY_ID", "")

        if not self._api_key:
            raise ValueError(
                "GPU cloud API key required. Set GPU_CLOUD_API_KEY env var "
                "or pass api_key parameter."
            )

        self._headers = {"X-API-KEY": self._api_key}

    def find_available_instance(
        self,
        gpu_type: str,
        num_gpus: int = 1,
    ) -> tuple[str, str, str, str]:
        """Find the cheapest available instance for the given GPU type.

        Args:
            gpu_type: GPU type (e.g. "A100_80G", "H100", "A10").
            num_gpus: Number of GPUs needed.

        Returns:
            Tuple of (cloud_provider, region, os, instance_type).
            Returns ("", "", "", "") if nothing is available.
        """
        response = requests.get(
            f"{self.BASE_URL}/instances/types",
            headers=self._headers,
            params={
                "gpu_type": gpu_type,
                "num_gpus": str(num_gpus),
                "available": True,
                "sort": "price",
            },
        )
        response.raise_for_status()

        for instance in response.json().get("instance_types", []):
            provider = instance.get("cloud", "")
            if provider in self.AVOID_PROVIDERS:
                continue

            region = instance["availability"][0].get("region", "")
            os_name = instance["configuration"]["os_options"][0]
            instance_type = instance["shade_instance_type"]

            if provider and region and os_name and instance_type:
                return provider, region, os_name, instance_type

        return "", "", "", ""

    def create_instance(
        self,
        cloud: str,
        region: str,
        instance_type: str,
        os: str,
        name: str,
        base64_script: str,
    ) -> Optional[str]:
        """Create a GPU instance with a startup script.

        The base64_script is a base64-encoded bash script that will be executed
        automatically when the instance boots. This is how you run training
        on the remote machine.

        Args:
            cloud: Cloud provider (from find_available_instance).
            region: Region (from find_available_instance).
            instance_type: Instance type (from find_available_instance).
            os: OS image (from find_available_instance).
            name: Human-readable name for the instance.
            base64_script: Base64-encoded bash startup script.

        Returns:
            Instance ID string, or None if creation failed.
        """
        payload = {
            "cloud": cloud,
            "region": region,
            "shade_instance_type": instance_type,
            "shade_cloud": True,
            "name": name,
            "launch_configuration": {
                "type": "script",
                "script_configuration": {
                    "base64_script": base64_script,
                },
            },
            "os": os,
            "ssh_key_id": self._ssh_key_id,
        }

        response = requests.post(
            f"{self.BASE_URL}/instances/create",
            json=payload,
            headers=self._headers,
        )

        if response.status_code != 200:
            print(f"[GPUCloudAPI] Create failed: {response.status_code} {response.text}")
            return None

        return response.json().get("id")

    def get_instance_info(self, instance_id: str) -> dict:
        """Get full instance info including status, IP, etc.

        Args:
            instance_id: Instance ID from create_instance().

        Returns:
            Instance info dict. Key fields:
                - status: "pending" | "active" | "deleted"
                - ip: Public IP address (available when active)
                - cloud: Provider name
        """
        response = requests.get(
            f"{self.BASE_URL}/instances/{instance_id}/info",
            headers=self._headers,
        )
        response.raise_for_status()
        return response.json()

    def get_instance_status(self, instance_id: str) -> str:
        """Get just the instance status.

        Returns:
            Status string: "pending" | "active" | "deleted"
        """
        info = self.get_instance_info(instance_id)
        return info.get("status", "")

    def terminate_instance(self, instance_id: str) -> bool:
        """Terminate and delete a GPU instance.

        IMPORTANT: Always call this when training is done to stop billing.

        Args:
            instance_id: Instance ID to terminate.

        Returns:
            True on success.
        """
        requests.post(
            f"{self.BASE_URL}/instances/{instance_id}/delete",
            headers=self._headers,
        )
        return True
