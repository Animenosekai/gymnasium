import math

import numpy as np
from gymnasium.neural.activation import Activation, vectorized


class Serf(Activation):
    """
    A serf activation function
    - f(x) = x * erf(x)
    - f'(x) = erf(x) + x * exp(-x^2) * 2 / sqrt(pi)
    """

    @classmethod
    
    def activate(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x
        """
        return x * math.erf(x)

    @classmethod
    @vectorized
    def derivative(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x
        """
        return math.erf(x) + x * np.exp(-np.power(x, 2)) * 2 / np.sqrt(np.pi)
