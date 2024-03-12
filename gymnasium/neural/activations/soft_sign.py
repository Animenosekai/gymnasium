import numpy as np
from gymnasium.neural.activation import Activation


class SoftSign(Activation):
    """
    A soft sign activation function
    - f(x) = x / (1 + |x|)
    - f'(x) = 1 / (1 + |x|)^2
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        cls
        x
        """
        return x / (1 + np.abs(x))

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        cls
        x
        """
        return 1 / np.power(1 + np.abs(x), 2)

