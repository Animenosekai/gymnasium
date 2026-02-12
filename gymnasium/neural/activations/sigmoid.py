from gymnasium import np
from gymnasium.differentiable import Differentiable


class Sigmoid(Differentiable):
    """
    A sigmoid activation function
    - f(x) = 1 / (1 + e^-x)
    - f'(x) = f(x) * (1 - f(x))
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return 1 / (1 + np.exp(-x))

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        val = self.compute(x)
        return val * (1 - val)


Logistic = Sigmoid
SoftStep = Sigmoid


class Swish(Differentiable):
    """
    A swish activation function
    - f(x) = x * sigmoid(x)
    - f'(x) = sigmoid(x) + x * sigmoid'(x)
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return x * Sigmoid().compute(x)

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return Sigmoid().compute(x) + x * Sigmoid().differentiate(x)


class SiLU(Differentiable):
    """
    A sigmoid linear unit activation function
    - f(x) = x * sigmoid(x)
    - f'(x) = sigmoid(x) + x * sigmoid'(x)
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return x * Sigmoid().compute(x)

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return Sigmoid().compute(x) + x * Sigmoid().differentiate(x)


SigmoidLU = SiLU
SigmoidLinearUnit = SiLU


class HardSigmoid(Differentiable):
    """
    A hard sigmoid activation function
    - f(x) = min(1, max(0, x / 2 + 0.5))
    - f'(x) = 0.5 if 0 < x < 1 else 0
    """

    def compute(self, x):
        """
        Parameters
        ----------
        x
        """
        y = x / 2 + 0.5
        y = np.where(y < 0, 0, y)
        return np.where(y > 1, 1, y)

    def differentiate(self, x):
        """
        Parameters
        ----------
        x
        """
        return np.where((x > 0) & (x < 1), 0.5, 0)
