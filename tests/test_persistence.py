"""Tests for network persistence (save/load)."""

import tempfile
from pathlib import Path

from gymnasium import Network, np
from gymnasium.neural.activations import ReLU, Softmax
from gymnasium.neural.layers import ActivationLayer, Linear


def test_save_load() -> None:
    """Test saving a network to disk and loading it back."""
    network = Network(
        layers=[
            Linear(5, 10),
            ActivationLayer(ReLU()),
            Linear(10, 2),
            ActivationLayer(Softmax()),
        ],
    )

    # Random input
    x = np.random.rand(1, 5)
    y_orig = network.predict(x)

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        path = Path(tmp.name)

    try:
        network.dump(str(path))

        loaded_network = Network.load(str(path))
        y_loaded = loaded_network.predict(x)

        assert np.allclose(y_orig, y_loaded)
        assert len(loaded_network.layers) == len(network.layers)
        assert loaded_network.layers[0].weights.shape == network.layers[0].weights.shape
    finally:
        if path.exists():
            path.unlink()
