"""Radial Basis activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class RadialBasis(Differentiable):
    """
    A radial basis activation function.

    - f(x) = e^(-x^2)
    - f'(x) = -2 * x * e^(-x^2)
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the radial basis activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.exp(-np.power(x, 2))

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the radial basis activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return -2 * x * np.exp(-np.power(x, 2))
