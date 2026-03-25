#!/usr/bin/env python3
"""
Quick demo to verify the provided mock components work correctly.
Run: python test_provided.py
"""

import json
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler

from provided.gpu_client import GPUClient

# ANSI colors
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


class WebhookHandler(BaseHTTPRequestHandler):
    events: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        WebhookHandler.events.append(body)
        event = body["event"]

        if event == "training_job.status_update":
            status = body["status"]
            color = GREEN if status == "Success" else RED if status == "Failed" else YELLOW
            error = f' — {body["error"]}' if "error" in body else ""
            print(f"    {color}[STATUS]{RESET} {status}{error}")

        elif event == "training_job.progress_update":
            epoch = body["epoch"]
            total_epochs = body["total_epochs"]
            step = body["step"]
            total_steps = body["total_steps"]
            loss = body["loss"]
            pct = body["global_step"] / (total_epochs * total_steps) * 100
            bar_len = 20
            filled = int(bar_len * pct / 100)
            bar = "█" * filled + "░" * (bar_len - filled)
            print(f"    {DIM}[PROGRESS]{RESET} epoch {epoch}/{total_epochs}  step {step}/{total_steps}  loss={loss:.4f}  {CYAN}{bar} {pct:.0f}%{RESET}")

        elif event == "training_job.checkpoint_saved":
            cp = body["checkpoint_number"]
            tl = body["metrics"]["train_loss"]
            el = body["metrics"]["eval_loss"]
            print(f"    {GREEN}[CHECKPOINT #{cp}]{RESET} train_loss={tl:.4f}  eval_loss={el:.4f}")

        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


def wait_for(predicate, timeout=60):
    start = time.time()
    while time.time() - start < timeout:
        if predicate():
            return True
        time.sleep(0.5)
    return False


def run_test(test_name, client, server_port, **create_kwargs):
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  {test_name}{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")
    WebhookHandler.events.clear()

    training_config = create_kwargs.pop("training_config")
    cancel_after_events = create_kwargs.pop("cancel_after_events", None)

    inst = client.create_instance(
        webhook_url=f"http://127.0.0.1:{server_port}/webhooks",
        training_config=training_config,
        **create_kwargs,
    )

    print(f"  Instance: {inst['id']}")
    print(f"  GPU: {inst['instance_type']} x{inst['num_gpus']}  (${inst['cost_per_hour']}/hr)")
    print(f"  Status: {YELLOW}pending{RESET} (waiting for provisioning...)")
    print()

    # Wait for active
    wait_for(lambda: (client.get_instance(inst["id"]) or {}).get("status") == "active")
    print(f"  Status: {GREEN}active{RESET} — training started\n")

    if cancel_after_events is not None:
        # Wait for N progress events, then cancel
        wait_for(lambda: len([e for e in WebhookHandler.events if e["event"] == "training_job.progress_update"]) >= cancel_after_events)
        time.sleep(0.5)
        print(f"\n  {RED}>>> Cancelling job (delete_instance) <<<{RESET}")
        client.delete_instance(inst["id"])
        print(f"  Status: {RED}deleted{RESET}")
        time.sleep(2)  # verify no more events arrive
    else:
        # Wait for terminal status
        wait_for(lambda: any(
            e.get("status") in ("Success", "Failed")
            for e in WebhookHandler.events
            if e["event"] == "training_job.status_update"
        ))
        time.sleep(0.5)

    # Summary
    status_events = [e for e in WebhookHandler.events if e["event"] == "training_job.status_update"]
    progress_events = [e for e in WebhookHandler.events if e["event"] == "training_job.progress_update"]
    checkpoint_events = [e for e in WebhookHandler.events if e["event"] == "training_job.checkpoint_saved"]
    final_status = status_events[-1]["status"] if status_events else "unknown"

    print(f"\n  {DIM}---{RESET}")
    print(f"  Total events: {len(WebhookHandler.events)}  ({len(progress_events)} progress, {len(checkpoint_events)} checkpoints, {len(status_events)} status)")

    if cancel_after_events is not None:
        print(f"  Result: {YELLOW}Cancelled{RESET} after {len(progress_events)} steps")
    elif final_status == "Success":
        print(f"  Result: {GREEN}Success{RESET}")
    else:
        error = status_events[-1].get("error", "")
        print(f"  Result: {RED}{final_status}{RESET} — {error}")

    return inst


def main():
    port = 9879
    server = HTTPServer(("127.0.0.1", port), WebhookHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    client = GPUClient()

    print(f"{BOLD}Available GPU types:{RESET}")
    for gpu in client.get_gpu_types():
        print(f"  {gpu['gpu_type']:12s}  {gpu['vram_gb']}GB VRAM  ${gpu['price_per_hour']}/hr")

    # Test 1: Happy path
    run_test(
        "Test 1: Happy Path",
        client, port,
        instance_type="A100_80G",
        name="happy-job",
        training_config={
            "training_job_id": "tr-happy-001",
            "num_epochs": 2,
            "steps_per_epoch": 4,
            "step_duration": 0.3,
        },
    )

    # Test 2: Training failure
    run_test(
        "Test 2: Training Failure (CUDA OOM at step 5)",
        client, port,
        instance_type="A100_80G",
        name="fail-job",
        training_config={
            "training_job_id": "tr-fail-001",
            "num_epochs": 2,
            "steps_per_epoch": 4,
            "step_duration": 0.3,
            "fail_at_step": 5,
        },
    )

    # Test 3: Cancellation
    run_test(
        "Test 3: Job Cancellation (cancel after 3 steps)",
        client, port,
        instance_type="A100_80G",
        name="cancel-job",
        cancel_after_events=3,
        training_config={
            "training_job_id": "tr-cancel-001",
            "num_epochs": 3,
            "steps_per_epoch": 10,
            "step_duration": 0.5,
        },
    )

    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{GREEN}{BOLD}  All tests completed!{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")

    server.shutdown()


if __name__ == "__main__":
    main()
