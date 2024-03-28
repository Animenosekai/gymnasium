import numpy as np
from gymnasium.differentiable import Differentiable


class HyperbolicTangent(Differentiable):
    """
    A hyperbolic tangent activation function
    - f(x) = tanh(x)
    - f'(x) = 1 - f(x)^2
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return np.tanh(x)
    
    compute_vector = classmethod(compute)

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return 1 - np.power(cls.activate(x), 2)
    
    differentiate_vector = classmethod(differentiate)


TanH = HyperbolicTangent
Tanh = HyperbolicTangent
tanh = HyperbolicTangent


class TanhExp(Differentiable):
    """
    A tanh exponential activation function
    - f(x) = tanh(e^x)
    - f'(x) = sech^2(e^x) * e^x
    """

    @classmethod
    def compute(cls, x):
        return np.tanh(np.exp(x))
    
    compute_vector = classmethod(compute)

    @classmethod
    def differentiate(cls, x):
        return np.power(1 / np.cosh(np.exp(x)), 2) * np.exp(x)
    
    differentiate_vector = classmethod(differentiate)

TanhExponential = TanhExp
TanhE = TanhExp
HyperbolicTangetExponential = TanhExp
