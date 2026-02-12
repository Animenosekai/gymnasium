"""Identity activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class Identity(Differentiable):
    """
    An identity activation function.

    - f(x) = x
    - f'(x) = 1
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the identity activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return x

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the identity activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.zeros_like(x) + 1


Linear = Identity
