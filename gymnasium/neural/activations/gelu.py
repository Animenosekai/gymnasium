"""GELU activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable
from gymnasium.neural.utils.erf import erf


class GELU(Differentiable):
    """
    A Gaussian error linear unit activation function.

    - f(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    - f'(x) = 0.5 * (1 + erf(x / sqrt(2)) + (x * exp(-x^2 / 2)) / sqrt(2 * pi))
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the GELU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return 0.5 * x * (1 + erf(x / np.sqrt(2)))

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the GELU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return 0.5 * (
            1
            + erf(x / np.sqrt(2))
            + x * np.exp(-np.power(x, 2) / 2) / np.sqrt(2 * np.pi)
        )


GaussianErrorLinearUnit = GELU
GaussianErrorLU = GELU
