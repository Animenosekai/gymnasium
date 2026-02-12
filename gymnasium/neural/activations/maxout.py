"""MaxOut activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class MaxOut(Differentiable):
    """
    A maxout activation function.

    - f(x) = max(x)
    - f'(x) = 1 if x = max(x) else 0
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the maxout activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.max(x, axis=1)

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the maxout activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        maximum = np.max(x, axis=1)
        return np.where(x == maximum, 1, 0)


Maxout = MaxOut
