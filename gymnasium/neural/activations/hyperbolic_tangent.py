"""Hyperbolic Tangent activation function."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class HyperbolicTangent(Differentiable):
    """
    A hyperbolic tangent activation function.

    - f(x) = tanh(x)
    - f'(x) = 1 - f(x)^2
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the hyperbolic tangent activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.tanh(x)

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the hyperbolic tangent activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return 1 - np.power(self.compute(x), 2)


TanH = HyperbolicTangent
Tanh = HyperbolicTangent
tanh = HyperbolicTangent


class TanhExp(Differentiable):
    """
    A tanh exponential activation function.

    - f(x) = tanh(e^x)
    - f'(x) = sech^2(e^x) * e^x
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the tanh exponential activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.tanh(np.exp(x))

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the tanh exponential activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.power(1 / np.cosh(np.exp(x)), 2) * np.exp(x)


TanhExponential = TanhExp
TanhE = TanhExp
HyperbolicTangetExponential = TanhExp
