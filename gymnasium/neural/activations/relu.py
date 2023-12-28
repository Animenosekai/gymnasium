from gymnasium.neural.activation import Activation

class ReLU(Activation):
    """
    A rectified linear unit activation function
    - f(x) = max(0, x)
    - f'(x) = 0 if x < 0 else 1
    """

    @classmethod
    def activate(cls, x):
        return max(0, x)

    @classmethod
    def derivative(cls, x):
        return 0 if x < 0 else 1


RectifiedLinearUnit = ReLU


class LeakyReLU(Activation):
    """
    A leaky rectified linear unit activation function
    - f(x) = max(0.01 * x, x)
    - f'(x) = 0.01 if x < 0 else 1
    """

    @classmethod
    def activate(cls, x):
        return max(0.01 * x, x)

    @classmethod
    def derivative(cls, x):
        return 0.01 if x < 0 else 1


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

    def activate(self, x):
        """
        Parameters
        ----------
        x
        cls
        """
        return max(self.alpha * x, x)

    def derivative(self, x):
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
    def activate(cls, x):
        return min(6, max(0, x))

    @classmethod
    def derivative(cls, x):
        return 0 if x < 0 else 1 if x < 6 else 0

RectifiedLinearUnit6 = ReLU6


class HardSwish(Activation):
    """
    A hard swish activation function
    - f(x) = x * ReLU6(x + 3) / 6
    - f'(x) = (1 / 6) * (x + 3) * (1 if -3 < x < 3 else 0)
    """

    @classmethod
    def activate(cls, x):
        return x * ReLU6.activate(x + 3) / 6

    @classmethod
    def derivative(cls, x):
        return 1 / 6 * (x + 3) * (1 if -3 < x < 3 else 0)

class SquaredReLU(Activation):
    """
    A squared rectified linear unit activation function
    - f(x) = ReLU(x)^2
    - f'(x) = 0 if x < 0 else 2 * x
    """

    @classmethod
    def activate(cls, x):
        return ReLU.activate(x) ** 2

    @classmethod
    def derivative(cls, x):
        return 0 if x < 0 else 2 * x

SquaredRectifiedLinearUnit = SquaredReLU
SquareReLU = SquaredReLU