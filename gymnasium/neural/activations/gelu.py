from gymnasium import np
from gymnasium.differentiable import Differentiable
from gymnasium.neural.utils.erf import erf


class GELU(Differentiable):
    """
    A Gaussian error linear unit activation function
    - f(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    - f'(x) = 0.5 * (1 + erf(x / sqrt(2)) + (x * exp(-x^2 / 2)) / sqrt(2 * pi))
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return 0.5 * x * (1 + erf(x / np.sqrt(2)))

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return 0.5 * (
            1
            + erf(x / np.sqrt(2))
            + x * np.exp(-np.power(x, 2) / 2) / np.sqrt(2 * np.pi)
        )


GaussianErrorLinearUnit = GELU
GaussianErrorLU = GELU

