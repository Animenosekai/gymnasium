"""Binary Step activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class BinaryStep(Differentiable):
    """
    A binary step activation function.

    - f(x) = 1 if x >= 0 else 0
    - f'(x) = 0
    """

    def compute(self: "BinaryStep", x: np.Tensor) -> np.Tensor:
        """
        Compute the binary step activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.where(x >= 0, 1, 0)

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the binary step activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.zeros_like(x)
