from gymnasium import np
from gymnasium.differentiable import Differentiable
from gymnasium.neural.utils.erf import erf


class GELU(Differentiable):
    """
    A Gaussian error linear unit activation function
    - f(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    - f'(x) = 0.5 * (1 + erf(x / sqrt(2)) + (x * exp(-x^2 / 2)) / sqrt(2 * pi))
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return 0.5 * x * (1 + erf(x / np.sqrt(2)))

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return 0.5 * (
            1
            + erf(x / np.sqrt(2))
            + x * np.exp(-np.power(x, 2) / 2) / np.sqrt(2 * np.pi)
        )


GaussianErrorLinearUnit = GELU
GaussianErrorLU = GELU
