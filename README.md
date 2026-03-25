# Work Trial: Mini Training Job Pipeline

## Context

You're building a simplified version of a **training job pipeline** — a core piece of our ML platform. The system manages the lifecycle of model fine-tuning jobs: users submit training configurations, the platform provisions GPU instances, executes training, tracks progress, and collects artifacts (model checkpoints).

This is an **one day trial**. We don't expect a production-ready system — we want to see how you **think, scope, design, and implement** under time constraints.

---

## Step 1: Local Pipeline with Mock GPU (Core)

Build the full training job pipeline using a **mock GPU client** that simulates GPU provisioning locally. This lets you iterate fast and focus on design.

### The Problem

Users of our platform want to fine-tune language models. They:

1. **Upload training datasets** (JSONL files with prompt/completion pairs)
2. **Configure a training job** — picking a base model, GPU type, and hyperparameters
3. **Submit the job** and monitor progress (loss curves, epoch progress)
4. **Retrieve results** — trained model checkpoints with evaluation metrics

Your job is to build the backend service that makes this possible. You decide what data models are needed, how they relate to each other, and how data flows through the system.

The `GPUClient` is your interface to GPU infrastructure. It handles instance provisioning and automatically runs a training process that sends progress updates via webhooks. **How you integrate your data models and pipeline logic around this client is the core design challenge.**

### Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                        YOUR SERVICE                            │
│                                                                │
│  ┌──────────┐    ┌──────────────────┐    ┌──────────────────┐  │
│  │ REST API │───→│ Job Orchestrator │───→│ Storage          │  │
│  │          │    │                  │    │                  │  │
│  │ POST /   │    │ • Create job     │    │  Your data model │  │
│  │ GET /    │    │ • Provision GPU  │    │  design goes     │  │
│  │ DELETE / │    │ • Track state    │    │  here            │  │
│  └──────────┘    │ • Cleanup        │    └──────────────────┘  │
│                  └────────┬─────────┘                          │
│                           │                                    │
│              ┌────────────▼────────────┐    (provided)         │
│              │ Mock GPUClient          │                       │
│              │ .create_instance()      │                       │
│              └────────────┬────────────┘                       │
│                           │ (5-15s delay, then runs locally)   │
│              ┌────────────▼────────────┐                       │
│              │ mock_training.py        │ (subprocess)          │
│              └────────────┬────────────┘                       │
│                           │ HTTP POST                          │
│              ┌────────────▼────────────┐                       │
│              │ Webhook Endpoint        │ ◄── your endpoint     │
│              │ POST /webhooks/training │                       │
│              └─────────────────────────┘                       │
└────────────────────────────────────────────────────────────────┘
```

### How It Works

```python
from provided.gpu_client import GPUClient

client = GPUClient()
instance = client.create_instance(
    instance_type="A100_80G",
    name="tr-xyz789",
    webhook_url="http://localhost:8000/webhooks/training",   # YOUR endpoint
    training_config={
        "training_job_id": "tr-xyz789",
        "num_epochs": 3,
        "steps_per_epoch": 10,
        "step_duration": 0.5,      # seconds per step (fast for testing)
        # "fail_at_step": 15,      # uncomment to simulate failure
    },
)
# Returns: {"id": "inst-abc...", "status": "pending", ...}

# ~5-15s later, webhooks arrive at your endpoint:
#   {"event": "training_job.status_update", "status": "Running", ...}
#   {"event": "training_job.progress_update", "step": 1, "loss": 2.31, ...}
#   ...
#   {"event": "training_job.checkpoint_saved", "checkpoint_number": 1, ...}
#   ...
#   {"event": "training_job.status_update", "status": "Success", ...}

# When done, clean up:
client.delete_instance(instance["id"])
```

### Requirements

**Must Have:**
- [ ] A working end-to-end flow: submit a training job → GPU provisioned → training runs → results stored
- [ ] REST API for managing training jobs and their dependencies
- [ ] Webhook handler to receive and process training events from the mock

**Should Have:**
- [ ] Job cancellation (terminate instance, update state)
- [ ] Input validation
- [ ] Concurrent jobs working simultaneously

**Nice to Have:**
- [ ] Cost tracking based on instance type and runtime

---

## Step 2: Real GPU Instances (Extension)

If you finish Step 1, swap the mock client for **real GPU cloud instances**. This tests your ability to work with real infrastructure, handle remote execution, and deal with real-world timing.

### What Changes

| Step 1 (Mock) | Step 2 (Real) |
|---|---|
| `GPUClient` — local simulation | `GPUCloudAPI` — real GPU cloud REST API |
| Training runs as local subprocess | Training runs on a remote GPU instance |
| Webhooks come from localhost | Webhooks come from the public internet |
| 5-15 second provisioning | 2-5 minute provisioning |
| No cost | Real GPU cost (~$2-3.50/hr) |

### The Key Challenge

In Step 1, the mock client handles everything — you just pass a `webhook_url` and `training_config`, and the mock launches a local subprocess.

In Step 2, you need to figure out: **how do I execute a script on a remote GPU instance and have it report back to my service?**

The `GPUCloudAPI.create_instance()` accepts a **base64-encoded bash startup script** via `launch_configuration`. This script runs automatically when the instance boots. You need to craft this script so that it:

1. Sets up the remote environment (Python is available on the instance)
2. Runs the training process (`remote_training.py` is provided)
3. Sends webhooks back to YOUR service

### Networking

Your service must be **reachable from the public internet** so the remote instance can send webhooks. You'll need to solve this (e.g. ngrok, public deploy, etc.).

### Provided for Step 2

- **`provided/gpu_cloud_api.py`** — Real GPU cloud API wrapper (create/terminate/status)
- **`provided/remote_training.py`** — Self-contained training script (zero external deps, Python 3 stdlib only) designed to run on a remote instance

### Example Flow

```python
import base64
from provided.gpu_cloud_api import GPUCloudAPI

api = GPUCloudAPI()  # reads GPU_CLOUD_API_KEY from env

# 1. Find available GPU
provider, region, os_name, instance_type = api.find_available_instance("A100_80G")

# 2. Craft a startup script (this is the part YOU design)
startup_script = f"""#!/bin/bash
# Download and run the training script on the remote instance
# How you get remote_training.py onto the instance is up to you.
# Options: curl from a URL, inline it, scp, etc.

python3 /path/to/remote_training.py \\
    --webhook-url "{your_public_webhook_url}" \\
    --job-id "{training_job_id}" \\
    --epochs 3 \\
    --steps-per-epoch 10 \\
    --step-duration 2.0
"""

# 3. Create the instance
instance_id = api.create_instance(
    cloud=provider,
    region=region,
    instance_type=instance_type,
    os=os_name,
    name=training_job_id,
    base64_script=base64.b64encode(startup_script.encode()).decode(),
)

# 4. Wait for webhooks... (same events as Step 1)
# 5. Terminate when done
api.terminate_instance(instance_id)
```

### Design Considerations for Step 2

- How do you abstract the GPU provider so Step 1 and Step 2 use the same orchestration logic?
- How do you handle the much longer provisioning time (polling? callbacks?)?
- What if the instance never comes up?
- What if the startup script fails silently?
- How do you get the training script onto the remote instance?

---

## Provided Components

These are your starting point. You may modify them if your design requires it — for example, if you want the training process to accept dataset paths or return artifact files, you're free to extend the mock accordingly.

```
provided/
├── gpu_client.py             # Step 1: Mock GPU client (local simulation)
├── gpu_cloud_api.py          # Step 2: Real GPU cloud API wrapper
├── mock_training.py          # Step 1: Mock training (used by mock client)
├── remote_training.py        # Step 2: Self-contained training for remote instances
└── sample_data/
    ├── train.jsonl            # Training dataset (1,600 examples)
    └── test.jsonl             # Test dataset (400 examples)
```

### Webhook Events (same for both steps)

| Event | Key Fields | Description |
|-------|-----------|-------------|
| `training_job.status_update` | `status`: Running/Success/Failed, `error` (if failed) | Training status change |
| `training_job.progress_update` | `epoch`, `step`, `total_steps`, `loss`, `global_step` | Per-step progress |
| `training_job.checkpoint_saved` | `checkpoint_number`, `metrics` (train_loss, eval_loss) | End-of-epoch checkpoint |

All events include `training_job_id` and `timestamp`.

### Sample Data

JSONL files for a text classification task. Each line has a `prompt` (news article text) and a `completion` (category label as a one-hot dict over World, Sports, Business, Sci/Tech). 1,600 training examples and 400 test examples.

---

## Constraints

- **Language**: Python (pick any framework — FastAPI, Flask, Django, etc.)
- **Database**: Your choice (SQLite, PostgreSQL, even in-memory is fine)
- **No frontend needed**: API-only is sufficient
- **Step 2 credentials**: Will be provided via environment variables (`GPU_CLOUD_API_KEY`, `GPU_CLOUD_SSH_KEY_ID`)

## How We Evaluate

1. **System Design**: How did you model the domain? What entities did you identify, how do they relate, and how does data flow through the pipeline? Did you think about state transitions and failure modes?
2. **Scoping & Milestones**: Did you set realistic milestones? Can you articulate what you'd do with more time? Did you make deliberate trade-offs?
3. **Implementation Quality**: Is the code clean, well-organized, and functional? Does the core flow work end-to-end?
4. **Edge Case Awareness**: Did you identify and handle (or at least acknowledge) failure scenarios?
5. **Abstraction Quality** (if attempting Step 2): How cleanly does your design adapt from mock to real infrastructure?

## Getting Started

1. Read through `provided/gpu_client.py` to understand the mock GPU client API.
2. Read the sample data files to understand the training data format.
3. **Design first**: Think about what entities exist in this system, how they relate, and how data flows from user input to training results. Sketch your architecture before coding.
4. Pick your framework and set up the project structure.
5. Build the happy path first: submit a job → GPU provisioned → webhooks received → results stored.
6. Layer in error handling, cancellation, and edge cases.
7. If time permits, attempt Step 2.

## Tips

- **Start simple, iterate.** A working end-to-end flow beats a half-built complex system.
- **Document your trade-offs.** If you skip something, note what you'd do differently.
- **Think about state.** The training job lifecycle is a state machine — draw it out.
- **Test fast.** Use `step_duration: 0.5` and `num_epochs: 2` for quick iteration.
- **Test failures.** Use `fail_at_step: 15` to simulate a crash mid-training.
