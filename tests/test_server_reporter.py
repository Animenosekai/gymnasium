"""Tests for the ServerReporter."""

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("pydantic")
pytest.importorskip("uvicorn")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from gymnasium import __version__
from gymnasium.neural.reports.server import ServerReporter
from gymnasium.neural.states.training import TrainingState


def _client_with_state() -> tuple[TestClient, TrainingState]:
    reporter = ServerReporter()
    reporter.training_state = TrainingState()
    client = TestClient(reporter.app)
    return client, reporter.training_state


def test_server_reporter_root_and_state() -> None:
    """Root and state endpoints return expected shapes."""
    client, _ = _client_with_state()

    root = client.get("/")
    assert root.status_code == 200
    payload = root.json()
    assert payload["version"] == __version__
    assert "GET /state" in payload["endpoints"]

    state = client.get("/state")
    assert state.status_code == 200
    state_payload = state.json()
    assert state_payload["status"] == "initializing"
    assert state_payload["epoch"] == 0


def test_server_reporter_controls() -> None:
    """Pause, resume, stop, and save endpoints update state."""
    client, training_state = _client_with_state()

    pause = client.post("/pause")
    assert pause.status_code == 200
    assert training_state.pause is True

    resume = client.post("/resume")
    assert resume.status_code == 200
    assert training_state.pause is False

    stop = client.post("/stop")
    assert stop.status_code == 200
    assert training_state.stop is True

    save = client.post("/save", params={"path": "checkpoint.npz"})
    assert save.status_code == 200
    assert training_state.save_path == "checkpoint.npz"


def test_server_reporter_hyper_updates() -> None:
    """Hyperparameter endpoints update the training state."""
    client, training_state = _client_with_state()

    lr = client.post("/hyper/learning_rate", params={"value": 0.05})
    assert lr.status_code == 200
    assert training_state.hyper.learning_rate == pytest.approx(0.05)

    batch = client.post("/hyper/batch_size", params={"value": 4})
    assert batch.status_code == 200
    assert training_state.hyper.batch_size == 4

    epochs = client.post("/hyper/epochs", params={"value": 3})
    assert epochs.status_code == 200
    assert training_state.hyper.epochs == 3
