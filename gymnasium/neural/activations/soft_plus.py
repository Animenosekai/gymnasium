"""SoftPlus and its variants activation functions."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class SoftPlus(Differentiable):
    """
    A soft plus activation function.

    - f(x) = ln(1 + e^x)
    - f'(x) = 1 / (1 + e^-x)
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the soft plus activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.log(1 + np.exp(x))

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the soft plus activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return 1 / (1 + np.exp(-x))


class Mish(Differentiable):
    """
    A mish activation function.

    - f(x) = x * tanh(softplus(x))
    - f'(x) = tanh(softplus(x)) + x * sech^2(softplus(x)) * 1 / (1 + e^x)
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the mish activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return x * np.tanh(SoftPlus().compute(x))

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the mish activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.tanh(SoftPlus().compute(x)) + x * np.power(
            1 / np.cosh(SoftPlus().compute(x)),
            2,
        ) * 1 / (1 + np.exp(x))


LOG_2 = np.log(2)


class ShiftedSoftPlus(Differentiable):
    """
    A shifted soft plus activation function.

    - f(x) = softplus(x) - ln(2)
    - f'(x) = softplus'(x)
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the shifted soft plus activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return SoftPlus().compute(x) - LOG_2

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the shifted soft plus activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return SoftPlus().differentiate(x)
