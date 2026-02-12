"""Arc Tangent activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class ArcTangent(Differentiable):
    """
    An arc tangent activation function.

    - f(x) = arctan(x)
    - f'(x) = 1 / (x^2 + 1)
    """

    def compute(self: "Differentiable", x: np.Tensor) -> np.Tensor:
        """
        Compute the arc tangent activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.arctan(x)

    def differentiate(self: "Differentiable", x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the arc tangent activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return 1 / (np.power(x, 2) + 1)


ArcTan = ArcTangent
Atan = ArcTangent
atan = ArcTangent
