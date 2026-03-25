#!/usr/bin/env python3
"""
Remote Training Script (Step 2)
================================
A self-contained mock training script designed to run on a remote GPU instance.
It has NO external dependencies — only Python 3 stdlib.

This is what should run on the GPU cloud instance in Step 2. Your startup script
(the base64-encoded bash script passed to GPUCloudAPI.create_instance) should
download and execute this script.

Usage on the remote instance:
    python3 remote_training.py \
        --webhook-url "https://your-public-url.ngrok.io/webhooks/training" \
        --job-id "tr-abc123" \
        --epochs 3 \
        --steps-per-epoch 10 \
        --step-duration 2.0

The script sends the same webhook events as mock_training.py:
    - training_job.status_update  (Running / Success / Failed)
    - training_job.progress_update (per-step with loss)
    - training_job.checkpoint_saved (end of each epoch)

Environment variables (optional):
    FAIL_AT_STEP  - If set, training fails at this global step (for testing)
"""

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.request

from typing import Optional


def send_webhook(url: str, payload: dict) -> bool:
    """Send a webhook POST request. Returns True on success."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return 200 <= resp.status < 300
    except Exception as e:
        print(f"[remote_training] Webhook failed: {e}", file=sys.stderr)
        return False


def simulate_training(
    webhook_url: str,
    job_id: str,
    num_epochs: int,
    steps_per_epoch: int,
    step_duration: float,
    fail_at_step: Optional[int] = None,
):
    """Run the mock training loop."""

    now = lambda: int(time.time())

    # Log to stdout for debugging on the remote instance
    print(f"[remote_training] Starting training job {job_id}")
    print(f"[remote_training] Config: epochs={num_epochs}, steps/epoch={steps_per_epoch}, step_duration={step_duration}s")
    print(f"[remote_training] Webhook URL: {webhook_url}")
    sys.stdout.flush()

    # --- Send "Running" status ---
    send_webhook(webhook_url, {
        "event": "training_job.status_update",
        "training_job_id": job_id,
        "status": "Running",
        "timestamp": now(),
    })

    # Simulate training with a decaying loss curve
    initial_loss = random.uniform(2.0, 3.5)
    global_step = 0

    for epoch in range(1, num_epochs + 1):
        epoch_losses = []

        for step in range(1, steps_per_epoch + 1):
            global_step += 1

            # Check for simulated failure
            if fail_at_step is not None and global_step >= fail_at_step:
                print(f"[remote_training] Simulated failure at step {global_step}", file=sys.stderr)
                send_webhook(webhook_url, {
                    "event": "training_job.status_update",
                    "training_job_id": job_id,
                    "status": "Failed",
                    "error": f"CUDA out of memory at step {global_step}",
                    "timestamp": now(),
                })
                sys.exit(1)

            # Simulate loss decay with noise
            progress = global_step / (num_epochs * steps_per_epoch)
            loss = initial_loss * math.exp(-2.5 * progress) + random.uniform(-0.05, 0.05)
            loss = max(0.01, loss)
            epoch_losses.append(loss)

            # Simulate step computation time
            time.sleep(step_duration)

            # Send progress update
            send_webhook(webhook_url, {
                "event": "training_job.progress_update",
                "training_job_id": job_id,
                "epoch": epoch,
                "total_epochs": num_epochs,
                "step": step,
                "total_steps": steps_per_epoch,
                "global_step": global_step,
                "loss": round(loss, 4),
                "timestamp": now(),
            })

            print(f"[remote_training] Epoch {epoch}/{num_epochs} Step {step}/{steps_per_epoch} Loss: {loss:.4f}")
            sys.stdout.flush()

        # --- End of epoch: send checkpoint ---
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        eval_loss = avg_loss + random.uniform(0.05, 0.15)

        send_webhook(webhook_url, {
            "event": "training_job.checkpoint_saved",
            "training_job_id": job_id,
            "checkpoint_number": epoch,
            "metrics": {
                "train_loss": round(avg_loss, 4),
                "eval_loss": round(eval_loss, 4),
            },
            "timestamp": now(),
        })

        print(f"[remote_training] Checkpoint {epoch} saved. Train loss: {avg_loss:.4f}, Eval loss: {eval_loss:.4f}")
        sys.stdout.flush()

    # --- Training complete ---
    send_webhook(webhook_url, {
        "event": "training_job.status_update",
        "training_job_id": job_id,
        "status": "Success",
        "timestamp": now(),
    })

    print(f"[remote_training] Training complete!")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description="Remote mock training script")
    parser.add_argument("--webhook-url", required=True, help="Webhook endpoint URL")
    parser.add_argument("--job-id", required=True, help="Training job ID")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--steps-per-epoch", type=int, default=10, help="Steps per epoch")
    parser.add_argument("--step-duration", type=float, default=2.0, help="Seconds per step")
    parser.add_argument("--fail-at-step", type=int, default=None, help="Fail at this global step")
    args = parser.parse_args()

    # Also check env var for fail_at_step
    fail_at_step = args.fail_at_step
    if fail_at_step is None:
        env_val = os.environ.get("FAIL_AT_STEP")
        if env_val:
            fail_at_step = int(env_val)

    simulate_training(
        webhook_url=args.webhook_url,
        job_id=args.job_id,
        num_epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        step_duration=args.step_duration,
        fail_at_step=fail_at_step,
    )


if __name__ == "__main__":
    main()
