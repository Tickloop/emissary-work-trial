from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from src.models.training_events import TrainingEvent
from src.models.training_runs import TrainingRun
from src.services.training_runs import get_training_run_status


def _make_run(
    status: str = "running",
    instance_type: str = "A100_80G",
    num_epochs: int = 3,
    step_duration: float = 0.5,
    elapsed_seconds: float = 3600.0,
) -> TrainingRun:
    now = datetime.now(timezone.utc)
    run = MagicMock(spec=TrainingRun)
    run.status = status
    run.instance_type = instance_type
    run.num_epochs = num_epochs
    run.steps_per_epoch = 10
    run.step_duration = step_duration
    run.created_at = now - timedelta(seconds=elapsed_seconds)
    run.updated_at = now
    return run


def _make_event(
    event_type: str,
    payload: dict,
    seconds_offset: int = 0,
) -> TrainingEvent:
    event = MagicMock(spec=TrainingEvent)
    event.event_type = event_type
    event.payload = payload
    event.event_timestamp = datetime.now(timezone.utc) - timedelta(
        seconds=seconds_offset
    )
    return event


def test_status_empty_events() -> None:
    run = _make_run()
    result = get_training_run_status(run, [])

    assert result.current_epoch is None
    assert result.current_step is None
    assert result.total_steps is None
    assert result.train_loss == []
    assert result.val_loss == []
    assert result.cost >= 0
    assert result.time_elapsed > 0


def test_status_uses_updated_at_when_completed() -> None:
    elapsed = 7200.0  # 2 hours
    run = _make_run(status="success", elapsed_seconds=elapsed, instance_type="A100_80G")

    result = get_training_run_status(run, [])

    # time_elapsed should be based on updated_at - created_at, approximately 2h
    assert result.time_elapsed == pytest.approx(elapsed, abs=1.0)
    # cost: 2h * $2.00/hr = $4.00
    assert result.cost == pytest.approx(4.0, abs=0.01)


def test_status_in_progress_uses_now() -> None:
    # For non-terminal status, time_elapsed should be > 0 and based on current time
    run = _make_run(status="running", elapsed_seconds=600.0)
    result = get_training_run_status(run, [])

    assert result.time_elapsed == pytest.approx(600.0, abs=2.0)


def test_status_cost_h100() -> None:
    # H100 at $3.50/hr for 1 hour = $3.50
    run = _make_run(status="success", instance_type="H100", elapsed_seconds=3600.0)
    result = get_training_run_status(run, [])

    assert result.cost == pytest.approx(3.50, abs=0.01)


def test_status_cost_a10() -> None:
    # A10 at $0.50/hr for 30 min = $0.25
    run = _make_run(status="success", instance_type="A10", elapsed_seconds=1800.0)
    result = get_training_run_status(run, [])

    assert result.cost == pytest.approx(0.25, abs=0.01)


def test_status_unknown_instance_type_zero_cost() -> None:
    run = _make_run(instance_type="UNKNOWN_GPU")
    result = get_training_run_status(run, [])

    assert result.cost == 0.0


def test_status_progress_event_populates_fields() -> None:
    run = _make_run()
    events = [
        _make_event(
            "training_job.progress_update",
            {
                "epoch": 2,
                "step": 7,
                "total_steps": 10,
                "global_step": 17,
                "loss": 1.5,
            },
        ),
    ]

    result = get_training_run_status(run, events)

    assert result.current_epoch == 2
    assert result.current_step == 7
    assert result.total_steps == 10


def test_status_latest_progress_event_wins() -> None:
    run = _make_run()
    events = [
        _make_event(
            "training_job.progress_update",
            {
                "epoch": 1,
                "step": 3,
                "total_steps": 10,
                "global_step": 3,
                "loss": 2.0,
            },
            seconds_offset=10,
        ),
        _make_event(
            "training_job.progress_update",
            {
                "epoch": 2,
                "step": 1,
                "total_steps": 10,
                "global_step": 11,
                "loss": 1.5,
            },
            seconds_offset=5,
        ),
    ]

    result = get_training_run_status(run, events)

    assert result.current_epoch == 2
    assert result.current_step == 1


def test_status_loss_lists_ordered() -> None:
    run = _make_run()
    events = [
        _make_event(
            "training_job.checkpoint_saved",
            {
                "checkpoint_number": 1,
                "metrics": {"train_loss": 2.0, "eval_loss": 2.2},
            },
            seconds_offset=300,
        ),
        _make_event(
            "training_job.checkpoint_saved",
            {
                "checkpoint_number": 2,
                "metrics": {"train_loss": 1.5, "eval_loss": 1.7},
            },
            seconds_offset=200,
        ),
        _make_event(
            "training_job.checkpoint_saved",
            {
                "checkpoint_number": 3,
                "metrics": {"train_loss": 1.0, "eval_loss": 1.2},
            },
            seconds_offset=100,
        ),
    ]

    result = get_training_run_status(run, events)

    assert result.train_loss == pytest.approx([2.0, 1.5, 1.0])
    assert result.val_loss == pytest.approx([2.2, 1.7, 1.2])


def test_status_total_epochs_from_run() -> None:
    run = _make_run(num_epochs=7)
    result = get_training_run_status(run, [])

    assert result.total_epochs == 7


def test_status_mixed_event_types() -> None:
    run = _make_run()
    events = [
        _make_event(
            "training_job.status_update",
            {
                "status": "Running",
                "training_job_id": "abc",
            },
            seconds_offset=400,
        ),
        _make_event(
            "training_job.progress_update",
            {
                "epoch": 1,
                "step": 5,
                "total_steps": 10,
                "global_step": 5,
                "loss": 1.9,
            },
            seconds_offset=300,
        ),
        _make_event(
            "training_job.checkpoint_saved",
            {
                "checkpoint_number": 1,
                "metrics": {"train_loss": 1.8, "eval_loss": 1.95},
            },
            seconds_offset=200,
        ),
    ]

    result = get_training_run_status(run, events)

    assert result.current_epoch == 1
    assert result.train_loss == pytest.approx([1.8])
    assert result.val_loss == pytest.approx([1.95])
