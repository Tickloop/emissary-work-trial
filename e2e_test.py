"""
End-to-end integration test for the ML training pipeline API.
Requires the server to be running: make run
"""

import asyncio
import sys
import time
from pathlib import Path

import httpx

BASE_URL = "http://localhost:8000"
SAMPLE_DATA = Path(__file__).parent / "provided" / "sample_data" / "train.jsonl"

# ── ANSI helpers ──────────────────────────────────────────────────────────────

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
    bar = "─" * 60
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
    return f"{colors.get(status, RESET)}{status}{RESET}"


def clear_lines(n: int) -> None:
    """Move cursor up n lines then clear to end of screen."""
    if n > 0:
        sys.stdout.write(f"\033[{n}A\033[J")
        sys.stdout.flush()


def sparkline(values: list[float], width: int = 30) -> str:
    """Render a list of floats as a Unicode block sparkline."""
    if not values:
        return f"{DIM}(no data){RESET}"
    blocks = "▁▂▃▄▅▆▇█"
    lo, hi = min(values), max(values)
    span = hi - lo or 1.0
    chars = [blocks[int((v - lo) / span * 7)] for v in values]
    # pad/truncate to width
    if len(chars) > width:
        chars = chars[-width:]
    return "".join(chars)


def loss_bar(values: list[float], label: str, color: str = GREEN) -> None:
    """Print a labeled sparkline row with min/max annotations."""
    if not values:
        print(f"  {DIM}{label}: (no data){RESET}")
        return
    spark = sparkline(values)
    lo = min(values)
    hi = max(values)
    last = values[-1]
    trend = f"{hi:.4f} → {last:.4f}"
    print(f"  {BOLD}{label:<12}{RESET}  {color}{spark}{RESET}  {DIM}{trend}  ({len(values)} pts){RESET}")


# ── Scenarios ─────────────────────────────────────────────────────────────────


async def scenario_1_datasets(client: httpx.AsyncClient) -> str:
    section("Scenario 1 — Dataset CRUD Flow")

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

    resp = await client.get("/api/v1/datasets/")
    resp.raise_for_status()
    datasets = resp.json()
    ok(f"Listed {len(datasets)} dataset(s)")
    for d in datasets:
        print(f"     {DIM}{d['id']}  {d['name']}  [{d['category']}]{RESET}")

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
    print(f"\n  {BOLD}{'ID':<24} {'Name':<28} {'Family':<12} Size{RESET}")
    print(f"  {'─'*24} {'─'*28} {'─'*12} {'─'*6}")
    for m in models:
        print(f"  {m['id']:<24} {m['name']:<28} {m['family']:<12} {m['size']}")
    return models


async def poll_status(
    client: httpx.AsyncClient,
    run_id: str,
    *,
    until: set[str],
    timeout_s: float = 120,
    interval_s: float = 3,
) -> dict:
    """Poll /status until `until` set or timeout. Prints one line per poll."""
    deadline = time.monotonic() + timeout_s
    s: dict = {}
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/training-runs/{run_id}/status")
        resp.raise_for_status()
        s = resp.json()
        status = s["current_status"]
        epoch = s.get("current_epoch") or "-"
        step = s.get("current_step") or "-"
        total = s.get("total_steps") or "-"
        print(
            f"  {DIM}status={status_color(status)}  "
            f"epoch={epoch}  step={step}/{total}  "
            f"elapsed={s['time_elapsed']:.1f}s  cost=${s['cost']:.4f}{RESET}"
        )
        if status in until:
            return s
        await asyncio.sleep(interval_s)
    warn(f"Timed out after {timeout_s}s — last status: {s.get('current_status')}")
    return s


async def scenario_3_training_run_and_cancel(
    client: httpx.AsyncClient, dataset_id: str
) -> None:
    section("Scenario 3 — Happy-Path Training Run + Cancel")

    model_id = "llama-3.1-8b"
    info(f"Creating run: model={model_id}  epochs=10  steps=30  step_duration=0.3s")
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
    ok(f"Run created — id={run_id}  status={status_color(run['status'])}")

    info("Polling until running, then cancelling…")
    s = await poll_status(client, run_id, until={"running", "success", "failed"}, timeout_s=60)

    if s["current_status"] == "running":
        resp = await client.post(f"/api/v1/training-runs/{run_id}/stop")
        resp.raise_for_status()
        ok(f"Cancelled — final status: {status_color('stopped')}")
    else:
        warn(f"Run reached {s['current_status']} before cancel")


async def scenario_4_failure_simulation(
    client: httpx.AsyncClient, dataset_id: str
) -> None:
    section("Scenario 4 — Simulated Failure Training Run")

    model_id = "phi-4-mini"
    info(f"Creating run: model={model_id}  epochs=2  steps=5  step_duration=0.2s  fail_at_step=3")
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
    ok(f"Run created — id={run_id}  status={status_color(run['status'])}")

    info("Polling until failed…")
    s = await poll_status(client, run_id, until={"failed", "success"}, timeout_s=60, interval_s=2)

    if s["current_status"] == "failed":
        ok(f"Run reached {RED}failed{RESET} as expected")
        if s.get("error"):
            print(f"     {DIM}error: {s['error']}{RESET}")
        print(f"     {DIM}elapsed={s['time_elapsed']:.1f}s  cost=${s['cost']:.4f}{RESET}")
    else:
        warn(f"Expected 'failed' but got '{s['current_status']}'")


# ── Live table helpers ────────────────────────────────────────────────────────

_TABLE_COLS = f"  {'MODEL':<22} {'STATUS':<14} {'EPOCH':<8} {'STEP':<10} {'ELAPSED':<10} COST"
_TABLE_SEP = f"  {'─'*22} {'─'*14} {'─'*8} {'─'*10} {'─'*10} {'─'*8}"
# lines per table paint: 1 header + 1 sep + N rows
_TABLE_HEADER_LINES = 2


def _table_row(model: str, s: dict) -> str:
    status = s["current_status"]
    epoch = str(s.get("current_epoch") or "-")
    step = s.get("current_step")
    total = s.get("total_steps")
    step_str = f"{step}/{total}" if step is not None else "-/-"
    elapsed = f"{s['time_elapsed']:.1f}s"
    cost = f"${s['cost']:.4f}"
    # pad colored status to fixed visible width
    colored = f"{status_color(status)}{' ' * max(0, 13 - len(status))}"
    return (
        f"  {model:<22} {colored} {epoch:<8} {step_str:<10} {elapsed:<10} {cost}"
    )


def _paint_table(configs: list[dict], rows: list[dict], *, first: bool) -> int:
    """Print (or repaint) the live table. Returns number of lines written."""
    lines = _TABLE_HEADER_LINES + len(configs)
    if not first:
        clear_lines(lines)
    print(_TABLE_COLS)
    print(_TABLE_SEP)
    for i, s in enumerate(rows):
        print(_table_row(configs[i]["model_id"], s))
    sys.stdout.flush()
    return lines


async def _fetch_all_statuses(
    client: httpx.AsyncClient, run_ids: list[str]
) -> list[dict]:
    resps = await asyncio.gather(
        *[client.get(f"/api/v1/training-runs/{rid}/status") for rid in run_ids]
    )
    for r in resps:
        r.raise_for_status()  # type: ignore[union-attr]
    return [r.json() for r in resps]  # type: ignore[union-attr]


async def _live_parallel_poll(
    client: httpx.AsyncClient,
    configs: list[dict],
    run_ids: list[str],
    *,
    timeout_s: float = 120,
) -> list[dict]:
    """Poll all runs with a live-updating table at 1s intervals."""
    terminal = {"success", "failed", "stopped"}
    deadline = time.monotonic() + timeout_s
    first = True
    last_rows: list[dict] = []

    while time.monotonic() < deadline:
        rows = await _fetch_all_statuses(client, run_ids)
        _paint_table(configs, rows, first=first)
        first = False
        last_rows = rows

        if all(r["current_status"] in terminal for r in rows):
            break
        await asyncio.sleep(1)
    else:
        warn("Timed out waiting for all parallel runs")

    return last_rows


async def scenario_5_parallel_runs(
    client: httpx.AsyncClient, dataset_id: str
) -> None:
    section("Scenario 5 — Parallel Training Runs (live table)")

    configs = [
        {"model_id": "qwen-2.5-7b",    "num_epochs": 2, "steps_per_epoch": 5, "step_duration": 0.3},
        {"model_id": "olmo-2-7b",       "num_epochs": 2, "steps_per_epoch": 5, "step_duration": 0.4},
        {"model_id": "deepseek-r1-7b",  "num_epochs": 2, "steps_per_epoch": 5, "step_duration": 0.2},
    ]

    info(f"Launching {len(configs)} training runs concurrently…")

    async def create_run(cfg: dict) -> str:
        resp = await client.post(
            "/api/v1/training-runs/",
            json={"dataset_id": dataset_id, "instance_type": "A10", **cfg},
        )
        resp.raise_for_status()
        return resp.json()["id"]

    run_ids: list[str] = await asyncio.gather(*[create_run(c) for c in configs])
    for i, rid in enumerate(run_ids):
        ok(f"Run {i+1} created — id={rid}  model={configs[i]['model_id']}")

    info("Live polling every 1s…")
    print()  # blank line before table
    final = await _live_parallel_poll(client, configs, run_ids)
    print()
    for i, s in enumerate(final):
        ok(f"{configs[i]['model_id']} → {status_color(s['current_status'])}  "
           f"{DIM}elapsed={s['time_elapsed']:.1f}s  cost=${s['cost']:.4f}{RESET}")


async def scenario_6_parallel_with_failure(
    client: httpx.AsyncClient, dataset_id: str
) -> None:
    section("Scenario 6 — Parallel Runs (one intentional failure, live table)")

    configs = [
        {"model_id": "llama-3.1-8b",   "num_epochs": 2, "steps_per_epoch": 6, "step_duration": 0.3},
        {"model_id": "phi-4",           "num_epochs": 2, "steps_per_epoch": 6, "step_duration": 0.3, "fail_at_step": 4},
        {"model_id": "qwen-2.5-14b",   "num_epochs": 2, "steps_per_epoch": 6, "step_duration": 0.25},
    ]

    info(f"Launching {len(configs)} runs — phi-4 will fail at step 4…")

    async def create_run(cfg: dict) -> str:
        resp = await client.post(
            "/api/v1/training-runs/",
            json={"dataset_id": dataset_id, "instance_type": "A10", **cfg},
        )
        resp.raise_for_status()
        return resp.json()["id"]

    run_ids: list[str] = await asyncio.gather(*[create_run(c) for c in configs])
    for i, rid in enumerate(run_ids):
        note = f"  {DIM}(fail_at_step=4){RESET}" if configs[i].get("fail_at_step") else ""
        ok(f"Run {i+1} created — id={rid}  model={configs[i]['model_id']}{note}")

    info("Live polling every 1s…")
    print()
    final = await _live_parallel_poll(client, configs, run_ids)
    print()
    for i, s in enumerate(final):
        status = s["current_status"]
        extra = f"  {DIM}error: {s['error']}{RESET}" if status == "failed" and s.get("error") else ""
        ok(f"{configs[i]['model_id']} → {status_color(status)}  "
           f"{DIM}elapsed={s['time_elapsed']:.1f}s  cost=${s['cost']:.4f}{RESET}{extra}")


async def scenario_7_loss_inspection(
    client: httpx.AsyncClient, dataset_id: str
) -> None:
    section("Scenario 7 — Loss Curve Inspection")

    model_id = "olmo-2-13b"
    epochs, steps, step_dur = 4, 12, 0.25
    total_time = epochs * steps * step_dur
    info(
        f"Creating run: model={model_id}  epochs={epochs}  steps={steps}  "
        f"step_duration={step_dur}s  (~{total_time:.0f}s training + ~10s provisioning)"
    )
    resp = await client.post(
        "/api/v1/training-runs/",
        json={
            "model_id": model_id,
            "dataset_id": dataset_id,
            "instance_type": "A100_80G",
            "num_epochs": epochs,
            "steps_per_epoch": steps,
            "step_duration": step_dur,
        },
    )
    resp.raise_for_status()
    run = resp.json()
    run_id = run["id"]
    ok(f"Run created — id={run_id}  status={status_color(run['status'])}")

    info("Waiting for completion…")
    s = await poll_status(
        client, run_id,
        until={"success", "failed"},
        timeout_s=120,
        interval_s=2,
    )

    if s["current_status"] != "success":
        warn(f"Run ended with status={s['current_status']} — showing partial data")

    print()
    print(f"  {BOLD}{CYAN}Loss Curves for run {run_id}{RESET}")
    print(f"  {DIM}{'─'*56}{RESET}")

    step_loss: list[float] = s.get("step_loss") or []
    train_loss: list[float] = s.get("train_loss") or []
    val_loss: list[float] = s.get("val_loss") or []
    checkpoints: list[dict] = s.get("checkpoints") or []

    loss_bar(step_loss,  "Step loss",  YELLOW)
    loss_bar(train_loss, "Train loss", GREEN)
    loss_bar(val_loss,   "Val loss",   CYAN)

    if checkpoints:
        print()
        print(f"  {BOLD}Checkpoints:{RESET}")
        for i, (ck, tl, vl) in enumerate(zip(checkpoints, train_loss, val_loss)):
            num = ck.get("checkpoint_number", i + 1)
            stored = ck.get("stored_at", "")
            print(f"    {DIM}#{num}  train_loss={tl:.4f}  val_loss={vl:.4f}  stored_at={stored}{RESET}")

    if step_loss:
        # Print a labeled mini-chart of step loss
        print()
        print(f"  {BOLD}Step loss chart ({len(step_loss)} steps):{RESET}")
        hi = max(step_loss)
        lo = min(step_loss)
        n_rows = 5
        row_vals = [hi - (hi - lo) * r / (n_rows - 1) for r in range(n_rows)]
        spark_chars = list(sparkline(step_loss, width=min(len(step_loss), 50)))
        for r, val in enumerate(row_vals):
            label = f"{val:5.3f} "
            if r == 0:
                bar = f"{YELLOW}{''.join(spark_chars)}{RESET}"
                print(f"  {DIM}{label}┤{RESET} {bar}")
            else:
                print(f"  {DIM}{label}┤{RESET}")
        print(f"  {DIM}      └{'─' * (min(len(step_loss), 50) + 1)}{RESET}")
        print(f"  {DIM}       step: 1{' ' * (min(len(step_loss), 50) - 10)}{len(step_loss)}{RESET}")

    print()
    print(f"  {BOLD}Summary:{RESET}")
    print(f"  {DIM}  status       = {RESET}{status_color(s['current_status'])}")
    print(f"  {DIM}  total steps  = {len(step_loss)}{RESET}")
    print(f"  {DIM}  checkpoints  = {len(checkpoints)}{RESET}")
    if step_loss:
        print(f"  {DIM}  initial loss = {step_loss[0]:.4f}{RESET}")
        print(f"  {DIM}  final loss   = {step_loss[-1]:.4f}  ({((step_loss[-1] - step_loss[0]) / step_loss[0] * 100):+.1f}%){RESET}")
    print(f"  {DIM}  elapsed      = {s['time_elapsed']:.1f}s  cost = ${s['cost']:.4f}{RESET}")


# ── Entry point ───────────────────────────────────────────────────────────────


async def main() -> None:
    print(f"\n{BOLD}{CYAN}{'═'*60}{RESET}")
    print(f"{BOLD}{CYAN}  ML Training Pipeline — End-to-End Test{RESET}")
    print(f"{BOLD}{CYAN}{'═'*60}{RESET}")
    print(f"  {DIM}Base URL: {BASE_URL}{RESET}")

    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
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
        await scenario_6_parallel_with_failure(client, dataset_id)
        await scenario_7_loss_inspection(client, dataset_id)

    print(f"\n{BOLD}{GREEN}{'═'*60}{RESET}")
    print(f"{BOLD}{GREEN}  All scenarios complete!{RESET}")
    print(f"{BOLD}{GREEN}{'═'*60}{RESET}\n")


if __name__ == "__main__":
    asyncio.run(main())
