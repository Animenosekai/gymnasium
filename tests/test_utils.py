"""Tests for utility functions."""

import pytest

from gymnasium import np
from gymnasium.neural.utils.erf import erf
from gymnasium.neural.utils.softmax import softmax
from gymnasium.neural.utils.transforms import column_to_image, image_to_column


def test_softmax_basic_properties() -> None:
    """Softmax outputs sum to 1 along axis."""
    inputs = np.array([[1.0, 2.0, 3.0]])
    outputs = softmax(inputs, axis=1)
    assert np.allclose(np.sum(outputs, axis=1), np.array([1.0]))


def test_softmax_overflow_fallback() -> None:
    """Softmax returns epsilon when overflow occurs."""
    inputs = np.array([1000.0, 1000.0])
    outputs = softmax(inputs, axis=0)
    assert np.all(outputs > 0)


def test_erf_symmetry() -> None:
    """erf(-x) == -erf(x) and erf(0) == 0."""
    x = np.array([-1.0, 0.0, 1.0])
    y = erf(x)
    assert np.allclose(y[0], -y[2])
    assert np.allclose(y[1], 0.0)


def test_transforms_roundtrip() -> None:
    """image_to_column and column_to_image round-trip for a simple case."""
    inputs = np.arange(1, 10, dtype=np.float64).reshape(1, 1, 3, 3)
    col = image_to_column(inputs, filter_h=1, filter_w=1, stride=1, pad=0)
    reconstructed = column_to_image(
        col,
        input_shape=inputs.shape,
        filter_h=1,
        filter_w=1,
        stride=1,
        pad=0,
    )
    assert np.array_equal(reconstructed, inputs)


def test_transforms_invalid_params() -> None:
    """Invalid convolution params raise in transforms."""
    inputs = np.zeros((1, 1, 3, 3))
    with pytest.raises(ValueError):
        image_to_column(inputs, filter_h=2, filter_w=2, stride=2, pad=0)

    col = np.zeros((1, 4))
    with pytest.raises(ValueError):
        column_to_image(col, input_shape=inputs.shape, filter_h=2, filter_w=2, stride=2)
