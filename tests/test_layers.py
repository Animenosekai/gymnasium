"""Tests for neural network layers."""

import pytest

from gymnasium import np
from gymnasium.neural.activations import Identity
from gymnasium.neural.layers import ActivationLayer, Dropout, Linear
from gymnasium.neural.optimizers import SGD
from gymnasium.neural.states import TrainingState


def test_linear_forward() -> None:
    """Test the forward pass of a linear layer."""
    layer = Linear(3, 2)
    # Set weights and biases to known values
    layer.weights = np.ones((3, 2))
    layer.biases = np.zeros(2)

    inputs = np.array([[1.0, 2.0, 3.0]])
    expected = np.array([[6.0, 6.0]])
    assert np.allclose(layer.forward(inputs), expected)


def test_linear_backward() -> None:
    """Test the backward pass of a linear layer."""
    layer = Linear(2, 2)
    layer.weights = np.ones((2, 2))
    layer.biases = np.zeros(2)

    state = TrainingState()
    inputs = np.array([[1.0, 1.0]])
    layer.forward(inputs)  # Cache inputs

    grad_output = np.array([[1.0, 1.0]])
    optimizer = SGD()
    layer.backward(grad_output, state, optimizer)


def test_dropout() -> None:
    """Test the dropout layer."""
    # Test dropout in training mode
    dropout = Dropout(0.5)
    inputs = np.ones((10, 10))

    # In training mode, some elements should be zeroed
    outputs = dropout.forward(inputs)
    assert np.any(outputs == 0.0)


def test_activation_layer_backward() -> None:
    """ActivationLayer backward applies activation derivative."""
    layer = ActivationLayer(Identity())
    inputs = np.array([[1.0, -2.0]])
    errors = np.array([[0.5, 0.5]])

    layer.forward(inputs)
    output = layer.backward(errors, state=None, optimizer=None)
    assert np.allclose(output, errors)


def test_dropout_backward_scaling() -> None:
    """Dropout backward applies mask and scaling."""
    dropout = Dropout(probability=0.5)
    mask = np.array([[1.0, 0.0], [0.0, 1.0]])
    dropout.cache.mask = mask
    errors = np.ones((2, 2))

    output = dropout.backward(errors, state=None, optimizer=None)
    expected = errors * mask * 2.0
    assert np.allclose(output, expected)


def test_cache_single_use() -> None:
    """Cache attributes are single-use and raise on second access."""
    layer = ActivationLayer(Identity())
    layer.cache.inputs = np.array([1.0])

    _ = layer.cache.inputs
    with pytest.raises(AttributeError):
        _ = layer.cache.inputs
