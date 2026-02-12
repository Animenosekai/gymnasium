"""Tests for optimizers."""

from gymnasium import np
from gymnasium.neural.optimizers import SGD, AdaGrad, Adam, RMSProp
from gymnasium.neural.states.training import TrainingState


def test_sgd_with_momentum() -> None:
    """SGD updates include momentum accumulation."""
    state = TrainingState()
    optimizer = SGD(learning_rate=0.1, momentum=0.9)

    current = np.array([1.0, -1.0])
    gradient = np.array([0.5, -0.5])

    output1 = optimizer.compute("w", current, gradient, state)
    velocity1 = -0.1 * gradient
    assert np.allclose(output1, current + velocity1)

    output2 = optimizer.compute("w", current, gradient, state)
    velocity2 = 0.9 * velocity1 - 0.1 * gradient
    assert np.allclose(output2, current + velocity2)


def test_rmsprop_basic_update() -> None:
    """RMSProp updates scale by running average of squared gradients."""
    state = TrainingState()
    optimizer = RMSProp(learning_rate=0.1, decay=0.0, epsilon=0.0)

    current = np.array([1.0, -2.0])
    gradient = np.array([1.0, -2.0])

    output = optimizer.compute("w", current, gradient, state)
    expected = current - 0.1 * np.array([1.0, -1.0])
    assert np.allclose(output, expected)


def test_adam_basic_update() -> None:
    """Adam update follows bias-corrected moment estimates."""
    state = TrainingState()
    optimizer = Adam(learning_rate=0.1, beta1=0.0, beta2=0.0, epsilon=0.0)

    current = np.array([1.0, 2.0])
    gradient = np.array([1.0, -3.0])

    output = optimizer.compute("w", current, gradient, state)
    expected = current - 0.1 * np.array([1.0, -1.0])
    assert np.allclose(output, expected)


def test_adagrad_basic_update() -> None:
    """AdaGrad uses accumulated decay and epsilon for stability."""
    state = TrainingState()
    optimizer = AdaGrad(learning_rate=0.1, epsilon=1e-8)

    current = np.array([1.0, 2.0])
    gradient = np.array([2.0, -4.0])

    output = optimizer.compute("w", current, gradient, state)
    expected = 0.1 * gradient / (np.sqrt(np.zeros_like(gradient)) + 1e-8)
    assert np.allclose(output, expected)
