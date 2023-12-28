import math

import numpy as np
from gymnasium.neural.activation import Activation


class Serf(Activation):
    """
    A serf activation function
    - f(x) = x * erf(x)
    - f'(x) = erf(x) + x * exp(-x^2) * 2 / sqrt(pi)
    """

    @classmethod
    def activate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return x * math.erf(x)

    @classmethod
    def derivative(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return math.erf(x) + x * np.exp(-np.power(x, 2)) * 2 / np.sqrt(np.pi)
