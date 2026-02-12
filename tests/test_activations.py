"""Tests for activation functions."""

from gymnasium import np
from gymnasium.neural.activations import ReLU, Sigmoid, Softmax, Tanh


def test_relu() -> None:
    """Test ReLU activation and its derivative."""
    relu = ReLU()
    inputs = np.array([-1.0, 0.0, 1.0, 2.0])
    expected = np.array([0.0, 0.0, 1.0, 2.0])
    assert np.allclose(relu.compute(inputs), expected)

    # Derivative
    grad = relu.differentiate(inputs)
    expected_grad = np.array([0.0, 0.0, 1.0, 1.0])
    assert np.allclose(grad, expected_grad)


def test_sigmoid() -> None:
    """Test Sigmoid activation and its derivative."""
    sigmoid = Sigmoid()
    inputs = np.array([0.0])
    assert np.allclose(sigmoid.compute(inputs), np.array([0.5]))

    # Derivative at 0 is 0.25
    grad = sigmoid.differentiate(inputs)
    assert np.allclose(grad, np.array([0.25]))


def test_tanh() -> None:
    """Test Tanh activation and its derivative."""
    tanh = Tanh()
    inputs = np.array([0.0])
    assert np.allclose(tanh.compute(inputs), np.array([0.0]))

    # Derivative at 0 is 1.0
    grad = tanh.differentiate(inputs)
    assert np.allclose(grad, np.array([1.0]))


def test_softmax() -> None:
    """Test Softmax activation."""
    softmax = Softmax()
    inputs = np.array([[1.0, 2.0, 3.0]])
    outputs = softmax.compute(inputs)
    assert np.allclose(np.sum(outputs), 1.0)
    assert outputs[0, 2] > outputs[0, 1] > outputs[0, 0]
