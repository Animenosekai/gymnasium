"""Tests for Set utilities."""

import pytest

from gymnasium import np
from gymnasium.neural.set import Set


def test_set_partition_sizes() -> None:
    """Partitioning returns expected sizes."""
    inputs = np.arange(20, dtype=np.float64).reshape(10, 2)
    expected = np.arange(10, dtype=np.float64).reshape(10, 1)
    dataset = Set(inputs=inputs, expected=expected)

    training, validation, test = dataset.partition(0.6, 0.2, 0.2)

    assert len(training) == 6
    assert len(validation) == 2
    assert len(test) == 2


def test_set_partition_invalid_sum() -> None:
    """Partitioning with invalid ratios raises."""
    inputs = np.arange(6, dtype=np.float64).reshape(3, 2)
    expected = np.arange(3, dtype=np.float64).reshape(3, 1)
    dataset = Set(inputs=inputs, expected=expected)

    with pytest.raises(ValueError):
        dataset.partition(0.5, 0.3)


def test_set_reorder_and_original() -> None:
    """Reordering and restoring original data works."""
    inputs = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    expected = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    dataset = Set(inputs=inputs, expected=expected)
    original_inputs = dataset.inputs.copy()
    original_expected = dataset.expected.copy()

    permutation = np.array([2, 0, 4, 1, 3])
    dataset.reorder(permutation)

    assert np.array_equal(dataset.inputs, original_inputs[permutation])
    assert np.array_equal(dataset.expected, original_expected[permutation])

    dataset.original()

    assert np.array_equal(dataset.inputs, original_inputs)
    assert np.array_equal(dataset.expected, original_expected)


def test_set_batches() -> None:
    """Batch iteration returns expected batch sizes."""
    inputs = np.arange(12, dtype=np.float64).reshape(6, 2)
    expected = np.arange(6, dtype=np.float64).reshape(6, 1)
    dataset = Set(inputs=inputs, expected=expected)

    batches = list(dataset.batches(2))
    assert [len(batch) for batch in batches] == [2, 2, 2]
