"""SoftSign activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class SoftSign(Differentiable):
    """
    A soft sign activation function.

    - f(x) = x / (1 + |x|)
    - f'(x) = 1 / (1 + |x|)^2
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the soft sign activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return x / (1 + np.abs(x))

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the soft sign activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return 1 / np.power(1 + np.abs(x), 2)
