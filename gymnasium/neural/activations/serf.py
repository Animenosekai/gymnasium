"""Serf activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable
from gymnasium.neural.utils.erf import erf


class Serf(Differentiable):
    """
    A serf activation function.

    - f(x) = x * erf(x)
    - f'(x) = erf(x) + x * exp(-x^2) * 2 / sqrt(pi)
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the serf activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return x * erf(x)

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the serf activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return erf(x) + x * np.exp(-np.power(x, 2)) * 2 / np.sqrt(np.pi)
