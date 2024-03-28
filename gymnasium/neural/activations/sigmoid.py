from gymnasium import np
from gymnasium.differentiable import Differentiable
from gymnasium.typed import Vector


class Sigmoid(Differentiable):
    """
    A sigmoid activation function
    - f(x) = 1 / (1 + e^-x)
    - f'(x) = f(x) * (1 - f(x))
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return 1 / (1 + np.exp(-x))

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        val = cls.compute(x)
        return val * (1 - val)

    compute_vector = classmethod(compute)

    @classmethod
    def differentiate_vector(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        val = cls.compute_vector(x)
        return val * (1 - val)


Logistic = Sigmoid
SoftStep = Sigmoid


class Swish(Differentiable):
    """
    A swish activation function
    - f(x) = x * sigmoid(x)
    - f'(x) = sigmoid(x) + x * sigmoid'(x)
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return x * Sigmoid.compute(x)

    @classmethod
    def compute_vector(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return x * Sigmoid.compute_vector(x)

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return Sigmoid.compute(x) + x * Sigmoid.differentiate(x)

    @classmethod
    def differentiate_vector(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return Sigmoid.compute_vector(x) + x * Sigmoid.differentiate_vector(x)


class SiLU(Differentiable):
    """
    A sigmoid linear unit activation function
    - f(x) = x * sigmoid(x)
    - f'(x) = sigmoid(x) + x * sigmoid'(x)
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return x * Sigmoid.compute(x)

    @classmethod
    def compute_vector(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return x * Sigmoid.compute_vector(x)

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return Sigmoid.compute(x) + x * Sigmoid.differentiate(x)

    @classmethod
    def differentiate_vector(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return Sigmoid.compute_vector(x) + x * Sigmoid.differentiate_vector(x)


SigmoidLU = SiLU
SigmoidLinearUnit = SiLU


class HardSigmoid(Differentiable):
    """
    A hard sigmoid activation function
    - f(x) = min(1, max(0, x / 2 + 0.5))
    - f'(x) = 0.5 if 0 < x < 1 else 0
    """

    @classmethod
    def compute(self, x):
        """
        Parameters
        ----------
        x
        """
        return min(1, max(0, x / 2 + 0.5))

    @classmethod
    def differentiate(self, x):
        """
        Parameters
        ----------
        x
        """
        return 0.5 if 0 < x < 1 else 0

