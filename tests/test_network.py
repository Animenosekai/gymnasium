"""Tests for the Network class."""

from gymnasium import Network, np
from gymnasium.neural.activations import Sigmoid
from gymnasium.neural.layers import ActivationLayer, Linear
from gymnasium.neural.losses import MeanSquareLoss
from gymnasium.neural.optimizers import SGD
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

    inputs = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ], dtype=np.float64)
    expected = np.array([
        [0],
        [1],
        [1],
        [0],
    ], dtype=np.float64)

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
