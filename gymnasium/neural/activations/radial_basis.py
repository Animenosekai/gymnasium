from gymnasium import np
from gymnasium.differentiable import Differentiable


class RadialBasis(Differentiable):
    """
    A radial basis activation function
    - f(x) = e^(-x^2)
    - f'(x) = -2 * x * e^(-x^2)
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return np.exp(-np.power(x, 2))

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return -2 * x * np.exp(-np.power(x, 2))
