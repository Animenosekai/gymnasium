import numpy as np
from gymnasium.neural.layer import Layer
from gymnasium.neural.neuron import Neuron
from gymnasium.neural.activations import Identity, Sigmoid, HardSigmoid, ReLU

lay = Layer.generate(2, 3, Sigmoid)
print(lay.forward(np.array([[4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]])))
# print(ReLU.activate(np.array([[-4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]])))