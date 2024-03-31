from gymnasium import np
from gymnasium.neural.utils.erf import erf
from gymnasium.differentiable import Differentiable


class Serf(Differentiable):
    """
    A serf activation function
    - f(x) = x * erf(x)
    - f'(x) = erf(x) + x * exp(-x^2) * 2 / sqrt(pi)
    """

    @classmethod
    def activate(self, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return x * erf(x)

    @classmethod
    def derivative(self, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return erf(x) + x * np.exp(-np.power(x, 2)) * 2 / np.sqrt(np.pi)
