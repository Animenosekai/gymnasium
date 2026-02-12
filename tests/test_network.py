"""Tests for the Network class."""

import tempfile
from pathlib import Path

from gymnasium import Network, np
from gymnasium.neural.activations import Sigmoid
from gymnasium.neural.layers import ActivationLayer, Linear
from gymnasium.neural.losses import MeanSquareLoss
from gymnasium.neural.optimizers import SGD
from gymnasium.neural.report import TrainingReport
from gymnasium.neural.set import Set


def test_network_xor_logic() -> None:
    """Test if a small network can handle XOR logic shapes and training pass."""
    # Small network to test if it can learn XOR
    network = Network(
        layers=[
            Linear(2, 4),
            ActivationLayer(Sigmoid()),
            Linear(4, 1),
            ActivationLayer(Sigmoid()),
        ],
        loss_func=MeanSquareLoss(),
        optimizer=SGD(learning_rate=0.1),
    )

    inputs = np.array(
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
        ],
        dtype=np.float64,
    )
    expected = np.array(
        [
            [0],
            [1],
            [1],
            [0],
        ],
        dtype=np.float64,
    )

    dataset = Set(inputs=inputs, expected=expected)

    # Check forward pass shape
    output = network.forward(inputs)
    assert output.shape == (4, 1)

    # Train for 1 epoch just to check stability
    network.train(dataset, epochs=1, batch_size=4)


def test_network_predict() -> None:
    """Test the predict method of the Network class."""
    network = Network(
        layers=[Linear(2, 1)],
        loss_func=MeanSquareLoss(),
        optimizer=SGD(),
    )
    inputs = np.array([[0.5, 0.5]])
    res = network.predict(inputs)
    assert res.shape == (1, 1)


class _CaptureReport(TrainingReport):
    def __init__(self) -> None:
        super().__init__()
        self.state = None
        self.training_len = 0
        self.validation_len = 0

    def handshake(self, state) -> None:
        super().handshake(state)
        self.state = state

    def finished_input_validation(self, state) -> None:
        self.training_len = len(state.sets.training)
        self.validation_len = len(state.sets.validation)


def test_network_train_records_validation_metrics() -> None:
    """Train once and ensure validation metrics are recorded."""
    network = Network(
        layers=[Linear(2, 2)],
        loss_func=MeanSquareLoss(),
        optimizer=SGD(learning_rate=0.1),
    )

    inputs = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )
    expected = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )
    dataset = Set(inputs=inputs, expected=expected)

    report = _CaptureReport()
    network.train(dataset, epochs=1, batch_size=2, validation_set=0.5, report=report)

    assert report.state is not None
    assert report.training_len == 2
    assert report.validation_len == 2
    assert report.state.epoch == 1
    assert len(report.state.losses) == 1
    assert len(report.state.accuracies) == 1


def test_network_train_save_path_triggers_dump() -> None:
    """Ensure save_path triggers a checkpoint dump during training."""

    class SaveOnEpochReport(_CaptureReport):
        def __init__(self, path: str) -> None:
            super().__init__()
            self._path = path

        def new_epoch(self, state) -> None:
            super().new_epoch(state)
            if state.epoch == 1:
                state.save_path = self._path

    network = Network(
        layers=[Linear(2, 2)],
        loss_func=MeanSquareLoss(),
        optimizer=SGD(learning_rate=0.1),
    )

    inputs = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )
    expected = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )
    dataset = Set(inputs=inputs, expected=expected)

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        path = Path(tmp.name)

    try:
        report = SaveOnEpochReport(str(path))
        network.train(
            dataset,
            epochs=1,
            batch_size=1,
            validation_set=0.0,
            report=report,
        )

        assert report.state is not None
        assert report.state.save_path is None
        assert report.state.save_event.is_set()
        assert path.exists()
        assert path.stat().st_size > 0
    finally:
        if path.exists():
            path.unlink()
