import math
import numpy as np
from gymnasium.neural.activation import Activation

class GELU(Activation):
    """
    A Gaussian error linear unit activation function
    - f(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    - f'(x) = 0.5 * (1 + erf(x / sqrt(2)) + (x * exp(-x^2 / 2)) / sqrt(2 * pi))
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1 + math.erf(x / np.sqrt(2)))

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        return 0.5 * (
            1
            + math.erf(x / np.sqrt(2))
            + x * np.exp(-np.power(x, 2) / 2) / np.sqrt(2 * np.pi)
        )

GaussianErrorLinearUnit = GELU
GaussianErrorLU = GELU