from gymnasium import np
from gymnasium.differentiable import Differentiable


class Identity(Differentiable):
    """
    An identity activation function
    - f(x) = x
    - f'(x) = 1
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return x

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return np.zeros_like(x) + 1


Linear = Identity
