from gymnasium import np
from gymnasium.differentiable import Differentiable


class RadialBasis(Differentiable):
    """
    A radial basis activation function
    - f(x) = e^(-x^2)
    - f'(x) = -2 * x * e^(-x^2)
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return np.exp(-np.power(x, 2))

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return -2 * x * np.exp(-np.power(x, 2))
