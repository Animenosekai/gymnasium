import numpy as np
from gymnasium.neural.layer import Layer
from gymnasium.neural.neuron import Neuron
from gymnasium.neural.activations import Identity

# lay = Layer([
#     Neuron(np.random.randn(3), 0, Identity),
#     Neuron(np.random.randn(3), 0),
#     Neuron(np.random.randn(3), 0),
# ])
lay = Layer.generate(2, 3, Identity)
print(lay.forward(np.array([4, 5, 6])))