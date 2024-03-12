import numpy as np
from gymnasium.neural.activation import Activation, vectorized


class Identity(Activation):
    """
    An identity activation function
    - f(x) = x
    - f'(x) = 1
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return x

    @classmethod
    @vectorized
    def derivative(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        float
        np.ndarray
        """
        return 1.0


Linear = Identity

