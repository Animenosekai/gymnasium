import numpy as np
from gymnasium.neural.activation import Activation

class Sigmoid(Activation):
    """
    A sigmoid activation function
    - f(x) = 1 / (1 + e^-x)
    - f'(x) = f(x) * (1 - f(x))
    """

    @classmethod
    def activate(cls, x):
        return 1 / (1 + np.exp(-x))

    @classmethod
    def derivative(cls, x):
        return cls.activate(x) * (1 - cls.activate(x))


Logistic = Sigmoid
SoftStep = Sigmoid


class Swish(Activation):
    """
    A swish activation function
    - f(x) = x * sigmoid(x)
    - f'(x) = sigmoid(x) + x * sigmoid'(x)
    """

    @classmethod
    def activate(cls, x):
        return x * Sigmoid.activate(x)

    @classmethod
    def derivative(cls, x):
        return Sigmoid.activate(x) + x * Sigmoid.derivative(x)

class SiLU(Activation):
    """
    A sigmoid linear unit activation function
    - f(x) = x * sigmoid(x)
    - f'(x) = sigmoid(x) + x * sigmoid'(x)
    """

    @classmethod
    def activate(cls, x):
        return x * Sigmoid.activate(x)

    @classmethod
    def derivative(cls, x):
        return Sigmoid.activate(x) + x * Sigmoid.derivative(x)

SigmoidLU = SiLU
SigmoidLinearUnit = SiLU


class HardSigmoid(Activation):
    """
    A hard sigmoid activation function
    - f(x) = min(1, max(0, x / 2 + 0.5))
    - f'(x) = 0.5 if 0 < x < 1 else 0
    """

    @classmethod
    def activate(cls, x):
        return min(1, max(0, x / 2 + 0.5))

    @classmethod
    def derivative(cls, x):
        return 0.5 if 0 < x < 1 else 0