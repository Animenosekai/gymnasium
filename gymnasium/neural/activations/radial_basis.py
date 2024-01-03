import numpy as np
from gymnasium.neural.activation import Activation

class RadialBasis(Activation):
    """
    A radial basis activation function
    - f(x) = e^(-x^2)
    - f'(x) = -2 * x * e^(-x^2)
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        return np.exp(-np.power(x, 2))

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        return -2 * x * np.exp(-np.power(x, 2))
