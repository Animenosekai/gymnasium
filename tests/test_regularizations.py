"""Tests for regularization methods."""

from gymnasium import np
from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.regularizations import L1, L2, Disabled
from gymnasium.neural.states.training import TrainingState


class _DummyWeightedLayer(WeightedLayer):
    def forward(self, inputs):
        return inputs

    def backward(self, errors, state, optimizer):
        return errors


def test_l1_regularization_bias() -> None:
    """L1 bias equals lambda times sum of absolute weights."""
    state = TrainingState()
    layer = _DummyWeightedLayer(weights=np.array([[1.0, -2.0]]), biases=np.array([0.0]))

    reg = L1(0.5)
    assert reg.factor(state) == 0.5
    assert reg.bias(state, layer) == 0.5 * 3.0


def test_l2_regularization_bias() -> None:
    """L2 bias equals lambda times sum of squared weights."""
    state = TrainingState()
    layer = _DummyWeightedLayer(weights=np.array([[2.0, -3.0]]), biases=np.array([0.0]))

    reg = L2(0.25)
    assert reg.factor(state) == 0.25
    assert reg.bias(state, layer) == 0.25 * (4.0 + 9.0)


def test_disabled_regularization() -> None:
    """Disabled regularization returns zero."""
    state = TrainingState()
    layer = _DummyWeightedLayer(weights=np.array([[1.0]]), biases=np.array([0.0]))

    reg = Disabled()
    assert reg.factor(state) == 0
    assert reg.bias(state, layer) == 0
