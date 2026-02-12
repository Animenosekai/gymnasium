import os
import pytest
import tempfile
from gymnasium import np, Network
from gymnasium.neural.layers import Linear, ActivationLayer
from gymnasium.neural.activations import ReLU, Softmax

def test_save_load():
    network = Network(
        layers=[
            Linear(5, 10),
            ActivationLayer(ReLU()),
            Linear(10, 2),
            ActivationLayer(Softmax())
        ]
    )
    
    # Random input
    x = np.random.rand(1, 5)
    y_orig = network.predict(x)
    
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        path = tmp.name
    
    try:
        network.dump(path)
        
        loaded_network = Network.load(path)
        y_loaded = loaded_network.predict(x)
        
        assert np.allclose(y_orig, y_loaded)
        assert len(loaded_network.layers) == len(network.layers)
        assert loaded_network.layers[0].weights.shape == network.layers[0].weights.shape
    finally:
        if os.path.exists(path):
            os.remove(path)
