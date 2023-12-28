import numpy as np
from gymnasium.neural.activation import Activation


class BentIdentity(Activation):
    """
    A bent identity activation function
    - f(x) = ((sqrt(x^2 + 1) - 1) / 2) + x
    - f'(x) = (x / (2 * sqrt(x^2 + 1))) + 1
    """

    @classmethod
    def activate(cls, x):
        return (np.sqrt(np.power(x, 2) + 1) - 1) / 2 + x

    @classmethod
    def derivative(cls, x):
        return x / (2 * np.sqrt(np.power(x, 2) + 1)) + 1
