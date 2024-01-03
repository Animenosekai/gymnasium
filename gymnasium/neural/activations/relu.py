import numpy as np
from gymnasium.neural.activation import Activation, vectorized


class ReLU(Activation):
    """
    A rectified linear unit activation function
    - f(x) = max(0, x)
    - f'(x) = 0 if x < 0 else 1
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        x[x < 0] = 0
        return x

    @classmethod
    @vectorized
    def derivative(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return 0 if x < 0 else 1


RectifiedLinearUnit = ReLU


class LeakyReLU(Activation):
    """
    A leaky rectified linear unit activation function
    - f(x) = max(0.01 * x, x)
    - f'(x) = 0.01 if x < 0 else 1
    """

    @classmethod
    @vectorized
    def activate(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return max(0.01 * x, x)

    @classmethod
    @vectorized
    def derivative(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return 0.01 if x < 0 else 1.0


LeakyRectifiedLinearUnit = LeakyReLU


class ParametricReLU(Activation):
    """
    A parametric rectified linear unit activation function
    - f(x) = max(alpha * x, x)
    - f'(x) = alpha if x < 0 else 1
    """

    def __init__(self, alpha: float) -> None:
        """
        Parameters
        ----------
        alpha: float
        """
        self.alpha = alpha
        super().__init__()

    @vectorized
    def activate(self, x: float) -> float:
        """
        Parameters
        ----------
        x
        cls
        """
        return max(self.alpha * x, x)

    @vectorized
    def derivative(self, x: float) -> float:
        """
        Parameters
        ----------
        x
        cls
        """
        return self.alpha if x < 0 else 1


ParametricRectifiedLinearUnit = ParametricReLU
PReLU = ParametricReLU


class ReLU6(Activation):
    """
    A rectified linear unit 6 activation function
    - f(x) = min(6, max(0, x))
    - f'(x) = 0 if x < 0 else 1 if x < 6 else 0
    """

    @classmethod
    @vectorized
    def activate(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x: float

        Returns
        -------
        float
        """
        return min(6, max(0, x))

    @classmethod
    @vectorized
    def derivative(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return 0 if x < 0 else 1 if x < 6 else 0


RectifiedLinearUnit6 = ReLU6


class HardSwish(Activation):
    """
    A hard swish activation function
    - f(x) = x * ReLU6(x + 3) / 6
    - f'(x) = (1 / 6) * (x + 3) * (1 if -3 < x < 3 else 0)
    """

    @classmethod
    @vectorized
    def activate(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return x * (min(6, max(0, x))) / 6

    @classmethod
    @vectorized
    def derivative(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return 1 / 6 * (x + 3) * (1 if -3 < x < 3 else 0)


class SquaredReLU(Activation):
    """
    A squared rectified linear unit activation function
    - f(x) = ReLU(x)^2
    - f'(x) = 0 if x < 0 else 2 * x
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return np.power(ReLU.activate(x), 2)

    @classmethod
    @vectorized
    def derivative(self, x: float) -> float:
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return 0 if x < 0 else 2 * x


SquaredRectifiedLinearUnit = SquaredReLU
SquareReLU = SquaredReLU

