from gymnasium import np
from gymnasium.differentiable import Differentiable
from gymnasium.neural.utils.erf import erf


class Serf(Differentiable):
    """
    A serf activation function
    - f(x) = x * erf(x)
    - f'(x) = erf(x) + x * exp(-x^2) * 2 / sqrt(pi)
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return x * erf(x)

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return erf(x) + x * np.exp(-np.power(x, 2)) * 2 / np.sqrt(np.pi)
