"""ReLU and its variants activation functions."""

from gymnasium import np
from gymnasium.differentiable import Differentiable


class ReLU(Differentiable):
    """
    A rectified linear unit activation function.

    - f(x) = max(0, x)
    - f'(x) = 0 if x < 0 else 1
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the ReLU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.where(x < 0, 0, x)

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the ReLU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.where(x <= 0, 0, 1)


RectifiedLinearUnit = ReLU


class LeakyReLU(Differentiable):
    """
    A leaky rectified linear unit activation function.

    - f(x) = max(0.01 * x, x)
    - f'(x) = 0.01 if x < 0 else 1
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the Leaky ReLU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        x[x < 0.01 * x] = 0.01 * x
        return x

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the Leaky ReLU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.where(x < 0, 0.01, 1)


LeakyRectifiedLinearUnit = LeakyReLU


class ParametricReLU(Differentiable):
    """
    A parametric rectified linear unit activation function.

    - f(x) = max(alpha * x, x)
    - f'(x) = alpha if x < 0 else 1
    """

    def __init__(self, alpha: float) -> None:
        """
        Initialize the Parametric ReLU activation function.

        Parameters
        ----------
        alpha : float
            The alpha parameter.

        """
        self.alpha = alpha

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the Parametric ReLU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        x[x < self.alpha * x] = self.alpha * x
        return x

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the Parametric ReLU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.where(x < 0, self.alpha, 1)


ParametricRectifiedLinearUnit = ParametricReLU
PReLU = ParametricReLU


class ReLU6(Differentiable):
    """
    A rectified linear unit 6 activation function.

    - f(x) = min(6, max(0, x))
    - f'(x) = 0 if x < 0 else 1 if x < 6 else 0
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the ReLU6 activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        x[x < 0] = 0
        x[x > 6] = 6
        return x

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the ReLU6 activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        x[x < 0] = 0
        return np.where(x < 6, 1, 0)


RectifiedLinearUnit6 = ReLU6


class HardSwish(Differentiable):
    """
    A hard swish activation function.

    - f(x) = x * ReLU6(x + 3) / 6
    - f'(x) = (1 / 6) * (x + 3) * (1 if -3 < x < 3 else 0)
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the Hard Swish activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        y = np.where(x < 0, 0, x)
        y[y > 6] = 6
        return x * y / 6

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the Hard Swish activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        y = np.where(x < 3, 1, 0)
        y = np.where(y > -3, 1, 0)
        return 1 / 6 * (x + 3) * y


class SquaredReLU(Differentiable):
    """
    A squared rectified linear unit activation function.

    - f(x) = ReLU(x)^2
    - f'(x) = 0 if x < 0 else 2 * x
    """

    def compute(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the squared ReLU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed values.

        """
        return np.power(ReLU().compute(x), 2)

    def differentiate(self, x: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the squared ReLU activation.

        Parameters
        ----------
        x : np.Tensor
            The input tensor.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        return np.where(x < 0, 0, 2 * x)


SquaredRectifiedLinearUnit = SquaredReLU
SquareReLU = SquaredReLU
