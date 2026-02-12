"""Softmax activation function."""

from gymnasium import np
from gymnasium import typed as t
from gymnasium.differentiable import Differentiable


class Softmax(Differentiable):
    """
    A softmax activation function

    - f(x_i) = exp(x_i) / sum(exp(x_j))
    - f'(x_i) = f(x_i) * (1 - f(x_i))
    """

    def compute(self: "Softmax", x: t.Tensor) -> t.Tensor:
        """
        Compute the softmax activation function.

        Parameters
        ----------
        x : t.Tensor
            The input to the function.

        Returns
        -------
        t.Tensor
            The output of the function.

        """
        # Subtract max for numerical stability
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def differentiate(self: "Softmax", x: t.Tensor) -> t.Tensor:
        """
        Compute the derivative of the softmax activation function.

        Parameters
        ----------
        x : t.Tensor
            The input to the activation function.

        Returns
        -------
        t.Tensor
            The derivative of the activation function.

        """
        # This is a simplified version often used when combined with CrossEntropy
        # In a generic way, for a single input it's a matrix, but here we usually
        # return the same shape as x.
        s = self.compute(x)
        return s * (1 - s)
