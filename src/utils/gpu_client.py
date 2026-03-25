"""
Mock GPU Cloud Client (Step 1)
================================
Mock GPU provisioning client for local development (Step 1).

Simulates GPU instance lifecycle without real cloud resources.
After create_instance(), waits 5–15s then spawns mock_training.py as a subprocess
that POSTs webhook events to your service.

To switch to real GPU provisioning (Step 2), replace GPUClient with GPUCloudAPI
in src/core/gpu_provider.py.

Usage:
    from src.utils.gpu_client import GPUClient

    client = GPUClient()

    # Create a GPU instance
    instance = client.create_instance(
        instance_type="A100_80G",
        name="my-training-job",
        webhook_url="http://localhost:8000/webhooks/training",
        training_config={
            "training_job_id": "tr-abc123",
            "num_epochs": 3,
            "steps_per_epoch": 10,
        },
    )
    # Returns: {"id": "inst-xxxx", "name": "my-training-job", "status": "pending", ...}

    # Poll instance status
    info = client.get_instance(instance["id"])
    # Returns: {"id": "...", "status": "pending"|"active"|"deleted", ...}

    # Terminate an instance
    client.delete_instance(instance["id"])

Lifecycle:
    - After create_instance(), status starts as "pending"
    - After a simulated provisioning delay (5-15s), status transitions to "active"
    - Once "active", a mock training process begins and sends webhook events to your webhook_url
    - After training completes (or fails), you should call delete_instance() to clean up

Webhook events sent by the mock training process:
    POST <webhook_url> with JSON body:

    1. Status update:
       {"event": "training_job.status_update", "training_job_id": "...", "status": "Running"|"Success"|"Failed", "timestamp": 1234567890}

    2. Progress update:
       {"event": "training_job.progress_update", "training_job_id": "...", "epoch": 1, "step": 5, "total_steps": 10, "loss": 0.45, "timestamp": 1234567890}

    3. Checkpoint saved:
       {"event": "training_job.checkpoint_saved", "training_job_id": "...", "checkpoint_number": 1, "metrics": {"train_loss": 0.32, "eval_loss": 0.41}, "timestamp": 1234567890}

Available GPU types (for reference):
    - "A10": ~$0.50/hr, 24GB VRAM
    - "A100_80G": ~$2.00/hr, 80GB VRAM
    - "H100": ~$3.50/hr, 80GB VRAM
"""

import os
import subprocess
import sys
import threading
import time
import uuid
from typing import Optional


class GPUClient:
    """Mock GPU cloud client for the work trial (Step 1).

    This simulates GPU instance provisioning locally. In Step 2, you'll
    replace this with a real GPU cloud API client that provisions actual
    GPU instances.
    """

    # Simulated GPU catalog
    GPU_CATALOG = {
        "A10": {"vram_gb": 24, "price_per_hour": 0.50},
        "A100_80G": {"vram_gb": 80, "price_per_hour": 2.00},
        "H100": {"vram_gb": 80, "price_per_hour": 3.50},
    }

    def __init__(self, api_key: str = "mock-gpu-key"):
        self._api_key = api_key
        self._instances: dict = {}
        self._processes: dict = {}
        self._lock = threading.Lock()

    def get_gpu_types(self) -> list[dict]:
        """List available GPU types with pricing.

        Returns:
            List of GPU type info dicts.
        """
        return [
            {"gpu_type": gpu_type, **info}
            for gpu_type, info in self.GPU_CATALOG.items()
        ]

    def create_instance(
        self,
        instance_type: str,
        name: str,
        webhook_url: str,
        training_config: dict,
        num_gpus: int = 1,
    ) -> dict:
        """Create a new GPU instance for training.

        Args:
            instance_type: GPU type (e.g. "A100_80G"). Must be in GPU_CATALOG.
            name: Human-readable name for the instance.
            webhook_url: URL where training progress webhooks will be sent.
            training_config: Configuration for the mock training process.
                Required keys:
                    - training_job_id (str): ID of the training job
                    - num_epochs (int): Number of training epochs (default: 3)
                    - steps_per_epoch (int): Steps per epoch (default: 10)
                Optional keys:
                    - fail_at_step (int): If set, training will fail at this global step
                    - step_duration (float): Seconds per step (default: 2.0)
            num_gpus: Number of GPUs (default: 1).

        Returns:
            Instance info dict with keys: id, name, status, instance_type, num_gpus,
            created_at, cloud_provider, region.

        Raises:
            ValueError: If instance_type is not in GPU_CATALOG.
        """
        if instance_type not in self.GPU_CATALOG:
            raise ValueError(
                f"Unknown instance type: {instance_type}. "
                f"Available: {list(self.GPU_CATALOG.keys())}"
            )

        instance_id = f"inst-{uuid.uuid4().hex[:12]}"
        now = int(time.time())

        instance = {
            "id": instance_id,
            "name": name,
            "status": "pending",
            "instance_type": instance_type,
            "num_gpus": num_gpus,
            "cost_per_hour": self.GPU_CATALOG[instance_type]["price_per_hour"] * num_gpus,
            "created_at": now,
            "cloud_provider": "mock-cloud",
            "region": "us-east-1",
        }

        with self._lock:
            self._instances[instance_id] = instance

        # Start background provisioning simulation
        thread = threading.Thread(
            target=self._simulate_provisioning,
            args=(instance_id, webhook_url, training_config),
            daemon=True,
        )
        thread.start()

        return dict(instance)

    def get_instance(self, instance_id: str) -> Optional[dict]:
        """Get current instance info including status.

        Args:
            instance_id: The instance ID returned from create_instance().

        Returns:
            Instance info dict, or None if not found.
        """
        with self._lock:
            instance = self._instances.get(instance_id)
            if instance is None:
                return None
            return dict(instance)

    def delete_instance(self, instance_id: str) -> bool:
        """Terminate and delete a GPU instance.

        This will kill the mock training process if it's still running.

        Args:
            instance_id: The instance ID to delete.

        Returns:
            True if instance was found and deleted, False if not found.
        """
        with self._lock:
            instance = self._instances.get(instance_id)
            if instance is None:
                return False
            instance["status"] = "deleted"

        # Kill training subprocess if running
        proc = self._processes.pop(instance_id, None)
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

        return True

    def list_instances(self) -> list[dict]:
        """List all instances.

        Returns:
            List of instance info dicts.
        """
        with self._lock:
            return [dict(inst) for inst in self._instances.values()]

    def _simulate_provisioning(
        self, instance_id: str, webhook_url: str, training_config: dict
    ):
        """Background thread that simulates GPU provisioning delay,
        then launches the mock training process."""
        import random

        # Simulate provisioning delay (5-15 seconds)
        delay = random.uniform(5, 15)
        time.sleep(delay)

        with self._lock:
            instance = self._instances.get(instance_id)
            if instance is None or instance["status"] == "deleted":
                return  # Instance was deleted while provisioning
            instance["status"] = "active"

        # Launch mock training script
        mock_script = os.path.join(os.path.dirname(__file__), "mock_training.py")

        training_job_id = training_config.get("training_job_id", "unknown")
        num_epochs = str(training_config.get("num_epochs", 3))
        steps_per_epoch = str(training_config.get("steps_per_epoch", 10))
        step_duration = str(training_config.get("step_duration", 2.0))

        cmd = [
            sys.executable,
            mock_script,
            "--webhook-url", webhook_url,
            "--job-id", training_job_id,
            "--epochs", num_epochs,
            "--steps-per-epoch", steps_per_epoch,
            "--step-duration", step_duration,
        ]

        fail_at_step = training_config.get("fail_at_step")
        if fail_at_step is not None:
            cmd.extend(["--fail-at-step", str(fail_at_step)])

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._processes[instance_id] = proc
        except Exception as e:
            print(f"[GPUClient] Failed to launch training process: {e}")
