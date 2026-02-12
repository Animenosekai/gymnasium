"""Bent Identity activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class BentIdentity(Differentiable):
    """
    A bent identity activation function.

    - f(x) = ((sqrt(x^2 + 1) - 1) / 2) + x
    - f'(x) = (x / (2 * sqrt(x^2 + 1))) + 1
    """

    def compute(self: "Differentiable", x: np.Tensor) -> np.Tensor:
        """
        Compute the bent identity activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return (np.sqrt(np.power(x, 2) + 1) - 1) / 2 + x

    def differentiate(self: "Differentiable", x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the bent identity activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return x / (2 * np.sqrt(np.power(x, 2) + 1)) + 1
