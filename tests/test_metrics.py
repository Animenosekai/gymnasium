"""Tests for metrics."""

from gymnasium import np
from gymnasium.neural.metric import Accuracy, Precision, Recall


def _one_hot(indices: list[int], num_classes: int) -> np.ndarray:
    data = np.zeros((len(indices), num_classes))
    for i, idx in enumerate(indices):
        data[i, idx] = 1.0
    return data


def test_metrics_perfect_classification() -> None:
    """Accuracy, precision, recall should be 1.0 for perfect predictions."""
    expected = _one_hot([0, 1, 2, 1], 3)
    predicted = expected.copy()

    assert Accuracy().compute(predicted, expected) == 1.0
    assert Precision().compute(predicted, expected) == 1.0
    assert Recall().compute(predicted, expected) == 1.0


def test_metrics_handle_single_dimension() -> None:
    """Metrics accept 1D inputs by expanding to 2D."""
    expected = np.array([1.0, 0.0, 0.0])
    predicted = np.array([1.0, 0.0, 0.0])

    assert Accuracy().compute(predicted, expected) == 1.0
