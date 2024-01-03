import numpy as np
from gymnasium.neural.activation import Activation


class HyperbolicTangent(Activation):
    """
    A hyperbolic tangent activation function
    - f(x) = tanh(x)
    - f'(x) = 1 - f(x)^2
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        cls
        x
        """
        return np.tanh(x)

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        cls
        x
        """
        return 1 - np.power(cls.activate(x), 2)


TanH = HyperbolicTangent
Tanh = HyperbolicTangent
tanh = HyperbolicTangent


class TanhExp(Activation):
    """
    A tanh exponential activation function
    - f(x) = tanh(e^x)
    - f'(x) = sech^2(e^x) * e^x
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        return np.tanh(np.exp(x))

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        return np.power(1 / np.cosh(np.exp(x)), 2) * np.exp(x)

TanhExponential = TanhExp
TanhE = TanhExp
HyperbolicTangetExponential = TanhExp
