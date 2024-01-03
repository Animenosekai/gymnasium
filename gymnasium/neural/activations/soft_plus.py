import numpy as np
from gymnasium.neural.activation import Activation


class SoftPlus(Activation):
    """
    A soft plus activation function
    - f(x) = ln(1 + e^x)
    - f'(x) = 1 / (1 + e^-x)
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        cls
        x
        """
        return np.log(1 + np.exp(x))

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        cls
        x
        """
        return 1 / (1 + np.exp(-x))

class Mish(Activation):
    """
    A mish activation function
    - f(x) = x * tanh(softplus(x))
    - f'(x) = tanh(softplus(x)) + x * sech^2(softplus(x)) * 1 / (1 + e^x)
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        return x * np.tanh(SoftPlus.activate(x))

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        return np.tanh(SoftPlus.activate(x)) + x * np.power(
            1 / np.cosh(SoftPlus.activate(x)), 2
        ) * 1 / (1 + np.exp(x))

class ShiftedSoftPlus(Activation):
    """
    A shifted soft plus activation function
    - f(x) = softplus(x) - ln(2)
    - f'(x) = softplus'(x)
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        return SoftPlus.activate(x) - np.log(2)

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        return SoftPlus.derivative(x)
