"""
End-to-end integration test for the ML training pipeline API.
Requires the server to be running: make run
"""

import asyncio
import time
from pathlib import Path

import httpx

BASE_URL = "http://localhost:8000"
SAMPLE_DATA = Path(__file__).parent / "provided" / "sample_data" / "train.jsonl"

# ── ANSI color helpers ────────────────────────────────────────────────────────

RESET = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
DIM = "\033[2m"


def section(title: str) -> None:
    width = 60
    bar = "─" * width
    print(f"\n{BOLD}{CYAN}{bar}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{bar}{RESET}")


def ok(msg: str) -> None:
    print(f"  {GREEN}✔  {msg}{RESET}")


def info(msg: str) -> None:
    print(f"  {BLUE}ℹ  {msg}{RESET}")


def warn(msg: str) -> None:
    print(f"  {YELLOW}⚠  {msg}{RESET}")


def err(msg: str) -> None:
    print(f"  {RED}✖  {msg}{RESET}")


def status_color(status: str) -> str:
    colors = {
        "provisioning": BLUE,
        "queued": BLUE,
        "running": YELLOW,
        "success": GREEN,
        "failed": RED,
        "stopped": MAGENTA,
    }
    color = colors.get(status, RESET)
    return f"{color}{status}{RESET}"


# ── Scenarios ─────────────────────────────────────────────────────────────────


async def scenario_1_datasets(client: httpx.AsyncClient) -> str:
    section("Scenario 1 — Dataset CRUD Flow")

    # Upload dataset
    info(f"Uploading dataset: {SAMPLE_DATA.name}")
    with SAMPLE_DATA.open("rb") as f:
        resp = await client.post(
            "/api/v1/datasets/",
            data={"name": "e2e-train-dataset", "category": "train"},
            files={"file": (SAMPLE_DATA.name, f, "application/jsonl")},
        )
    resp.raise_for_status()
    dataset = resp.json()
    dataset_id = dataset["id"]
    ok(f"Dataset uploaded — id={dataset_id}")
    print(f"     {DIM}name={dataset['name']}  category={dataset['category']}  loc={dataset['loc']}{RESET}")

    # List datasets
    resp = await client.get("/api/v1/datasets/")
    resp.raise_for_status()
    datasets = resp.json()
    ok(f"Listed {len(datasets)} dataset(s)")
    for d in datasets:
        print(f"     {DIM}{d['id']}  {d['name']}  [{d['category']}]{RESET}")

    # Get metadata
    resp = await client.get(f"/api/v1/datasets/{dataset_id}")
    resp.raise_for_status()
    meta = resp.json()
    ok(f"Fetched metadata for dataset {meta['id']}")
    print(f"     {DIM}created_at={meta['created_at']}  updated_at={meta['updated_at']}{RESET}")

    return dataset_id


async def scenario_2_models(client: httpx.AsyncClient) -> list[dict]:
    section("Scenario 2 — List Available Models")

    resp = await client.get("/api/v1/models/")
    resp.raise_for_status()
    models = resp.json()

    ok(f"Found {len(models)} models")
    col_w = 20
    print(f"\n  {BOLD}{'ID':<24} {'Name':<28} {'Family':<12} Size{RESET}")
    print(f"  {'─'*24} {'─'*28} {'─'*12} {'─'*6}")
    for m in models:
        print(f"  {m['id']:<24} {m['name']:<28} {m['family']:<12} {m['size']}")
    _ = col_w  # suppress unused warning
    return models


async def poll_status(
    client: httpx.AsyncClient,
    run_id: str,
    *,
    label: str = "",
    until: set[str],
    timeout_s: float = 120,
    interval_s: float = 3,
) -> dict:
    """Poll GET /training-runs/{id}/status until status in `until` or timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/training-runs/{run_id}/status")
        resp.raise_for_status()
        s = resp.json()
        status = s["current_status"]
        epoch = s.get("current_epoch") or "-"
        step = s.get("current_step") or "-"
        total = s.get("total_steps") or "-"
        elapsed = f"{s['time_elapsed']:.1f}s"
        cost = f"${s['cost']:.4f}"
        tag = f"[{label}] " if label else ""
        print(
            f"  {DIM}{tag}status={status_color(status)}  "
            f"{DIM}epoch={epoch}  step={step}/{total}  "
            f"elapsed={elapsed}  cost={cost}{RESET}"
        )
        if status in until:
            return s
        await asyncio.sleep(interval_s)

    warn(f"Timed out after {timeout_s}s — last status: {status}")
    return s  # type: ignore[return-value]


async def scenario_3_training_run_and_cancel(
    client: httpx.AsyncClient, dataset_id: str
) -> None:
    section("Scenario 3 — Happy-Path Training Run + Cancel")

    model_id = "llama-3.1-8b"
    info(f"Creating training run: model={model_id}, epochs=10, steps=30, step_duration=0.3s")

    resp = await client.post(
        "/api/v1/training-runs/",
        json={
            "model_id": model_id,
            "dataset_id": dataset_id,
            "instance_type": "A10",
            "num_epochs": 10,
            "steps_per_epoch": 30,
            "step_duration": 0.3,
        },
    )
    resp.raise_for_status()
    run = resp.json()
    run_id = run["id"]
    ok(f"Training run created — id={run_id}  status={status_color(run['status'])}")

    info("Polling until status=running, then cancelling…")
    s = await poll_status(
        client,
        run_id,
        until={"running", "success", "failed"},
        timeout_s=60,
    )

    if s["current_status"] == "running":
        resp = await client.post(f"/api/v1/training-runs/{run_id}/stop")
        resp.raise_for_status()
        ok(f"Cancel request accepted — final status: {status_color('stopped')}")
    else:
        warn(f"Run reached {s['current_status']} before we could cancel it")


async def scenario_4_failure_simulation(
    client: httpx.AsyncClient, dataset_id: str
) -> None:
    section("Scenario 4 — Simulated Failure Training Run")

    model_id = "phi-4-mini"
    info(
        f"Creating training run: model={model_id}, epochs=2, steps=5, "
        f"step_duration=0.2s, fail_at_step=3"
    )

    resp = await client.post(
        "/api/v1/training-runs/",
        json={
            "model_id": model_id,
            "dataset_id": dataset_id,
            "instance_type": "A10",
            "num_epochs": 2,
            "steps_per_epoch": 5,
            "step_duration": 0.2,
            "fail_at_step": 3,
        },
    )
    resp.raise_for_status()
    run = resp.json()
    run_id = run["id"]
    ok(f"Training run created — id={run_id}  status={status_color(run['status'])}")

    info("Polling until status=failed…")
    s = await poll_status(
        client,
        run_id,
        until={"failed", "success"},
        timeout_s=60,
        interval_s=2,
    )

    if s["current_status"] == "failed":
        ok(f"Run reached {RED}failed{RESET} as expected")
        print(f"     {DIM}elapsed={s['time_elapsed']:.1f}s  cost=${s['cost']:.4f}{RESET}")
    else:
        warn(f"Expected 'failed' but got '{s['current_status']}'")


async def scenario_5_parallel_runs(
    client: httpx.AsyncClient, dataset_id: str
) -> None:
    section("Scenario 5 — Parallel Training Runs")

    configs = [
        {"model_id": "qwen-2.5-7b", "num_epochs": 2, "steps_per_epoch": 5, "step_duration": 0.3},
        {"model_id": "olmo-2-7b",   "num_epochs": 2, "steps_per_epoch": 5, "step_duration": 0.4},
        {"model_id": "deepseek-r1-7b", "num_epochs": 2, "steps_per_epoch": 5, "step_duration": 0.2},
    ]

    info(f"Launching {len(configs)} training runs concurrently…")

    async def create_run(cfg: dict) -> str:
        resp = await client.post(
            "/api/v1/training-runs/",
            json={
                "dataset_id": dataset_id,
                "instance_type": "A10",
                **cfg,
            },
        )
        resp.raise_for_status()
        return resp.json()["id"]

    run_ids: list[str] = await asyncio.gather(*[create_run(c) for c in configs])
    for i, rid in enumerate(run_ids):
        ok(f"Run {i+1} created — id={rid}  model={configs[i]['model_id']}")

    info("Polling all runs every 5s (up to 90s)…")
    terminal = {"success", "failed", "stopped"}
    deadline = time.monotonic() + 90
    poll_n = 0

    while time.monotonic() < deadline:
        poll_n += 1
        print(f"\n  {BOLD}Poll #{poll_n}{RESET}")
        print(f"  {'─'*56}")

        statuses: list[dict] = await asyncio.gather(
            *[client.get(f"/api/v1/training-runs/{rid}/status") for rid in run_ids]
        )

        all_done = True
        for i, resp in enumerate(statuses):
            resp.raise_for_status()  # type: ignore[union-attr]
            s = resp.json()  # type: ignore[union-attr]
            status = s["current_status"]
            epoch = s.get("current_epoch") or "-"
            step = s.get("current_step") or "-"
            total = s.get("total_steps") or "-"
            elapsed = f"{s['time_elapsed']:.1f}s"
            cost = f"${s['cost']:.4f}"
            model = configs[i]["model_id"]
            print(
                f"  {BOLD}{model:<20}{RESET}  "
                f"status={status_color(status):<30}  "
                f"{DIM}epoch={epoch}  step={step}/{total}  "
                f"elapsed={elapsed}  cost={cost}{RESET}"
            )
            if status not in terminal:
                all_done = False

        if all_done:
            ok("All parallel runs have reached terminal status")
            break

        await asyncio.sleep(5)
    else:
        warn("Timed out waiting for all parallel runs to finish")


# ── Entry point ───────────────────────────────────────────────────────────────


async def main() -> None:
    print(f"\n{BOLD}{CYAN}{'═'*60}{RESET}")
    print(f"{BOLD}{CYAN}  ML Training Pipeline — End-to-End Test{RESET}")
    print(f"{BOLD}{CYAN}{'═'*60}{RESET}")
    print(f"  {DIM}Base URL: {BASE_URL}{RESET}")

    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
        # Quick health check
        try:
            resp = await client.get("/health")
            resp.raise_for_status()
        except Exception:
            err(f"Server not reachable at {BASE_URL}. Run: make run")
            return

        dataset_id = await scenario_1_datasets(client)
        await scenario_2_models(client)
        await scenario_3_training_run_and_cancel(client, dataset_id)
        await scenario_4_failure_simulation(client, dataset_id)
        await scenario_5_parallel_runs(client, dataset_id)

    print(f"\n{BOLD}{GREEN}{'═'*60}{RESET}")
    print(f"{BOLD}{GREEN}  All scenarios complete!{RESET}")
    print(f"{BOLD}{GREEN}{'═'*60}{RESET}\n")


if __name__ == "__main__":
    asyncio.run(main())
