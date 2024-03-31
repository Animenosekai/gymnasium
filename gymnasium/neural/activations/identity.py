from gymnasium import np
from gymnasium.differentiable import Differentiable


class Identity(Differentiable):
    """
    An identity activation function
    - f(x) = x
    - f'(x) = 1
    """

    @classmethod
    def compute(cls, x):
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
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return np.zeros_like(x) + 1


Linear = Identity

