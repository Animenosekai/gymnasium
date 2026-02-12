"""ELU and SELU activation functions."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class ELU(Differentiable):
    """
    An exponential linear unit activation function.

    - f(x) = alpha * (e^x - 1) if x < 0 else x
    - f'(x) = f(x) + alpha if x < 0 else 1
    """

    def __init__(self, alpha: float) -> None:
        """
        Initialize the ELU activation function.

        Parameters
        ----------
        alpha : float
            The alpha parameter.

        """
        self.alpha = alpha

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the ELU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.where(x < 0, self.alpha * (np.exp(x) - 1), x)

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the ELU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.where(x < 0, self.alpha * (np.exp(x) - 1) + self.alpha, 1)


ExponentialLU = ELU
ExponentialLinearUnit = ELU


class SELU(Differentiable):
    """
    A scaled exponential linear unit activation function.

    - f(x) = beta * (alpha * (e^x - 1) if x < 0 else x)
    - f'(x) = beta * (alpha if x < 0 else 1)
    """

    def __init__(self, alpha: float, beta: float) -> None:
        """
        Initialize the SELU activation function.

        Parameters
        ----------
        alpha : float
            The alpha parameter.
        beta : float
            The beta parameter.

        """
        self.alpha = alpha
        self.beta = beta

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the SELU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.where(x < 0, self.beta * self.alpha * (np.exp(x) - 1), self.beta * x)

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the SELU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.where(x < 0, self.beta * self.alpha, self.beta)


ScaledExponentialLU = SELU
ScaledExponentialLinearUnit = SELU
