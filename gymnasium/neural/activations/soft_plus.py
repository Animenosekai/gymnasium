import numpy as np
from gymnasium.differentiable import Differentiable
from gymnasium.typed import Vector


class SoftPlus(Differentiable):
    """
    A soft plus activation function
    - f(x) = ln(1 + e^x)
    - f'(x) = 1 / (1 + e^-x)
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return np.log(1 + np.exp(x))
    
    compute_vector = classmethod(compute)

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return 1 / (1 + np.exp(-x))
    
    differentiate_vector = classmethod(differentiate)

class Mish(Differentiable):
    """
    A mish activation function
    - f(x) = x * tanh(softplus(x))
    - f'(x) = tanh(softplus(x)) + x * sech^2(softplus(x)) * 1 / (1 + e^x)
    """

    @classmethod
    def compute(cls, x):
        return x * np.tanh(SoftPlus.compute(x))
    
    @classmethod
    def compute_vector(cls, x):
        return x * np.tanh(SoftPlus.compute_vector(x))

    @classmethod
    def differentiate(cls, x):
        return np.tanh(SoftPlus.compute(x)) + x * np.power(
            1 / np.cosh(SoftPlus.compute(x)), 2
        ) * 1 / (1 + np.exp(x))
    
    @classmethod
    def differentiate_vector(cls, x):
        return np.tanh(SoftPlus.compute_vector(x)) + x * np.power(
            1 / np.cosh(SoftPlus.compute_vector(x)), 2
        ) * 1 / (1 + np.exp(x))


class ShiftedSoftPlus(Differentiable):
    """
    A shifted soft plus activation function
    - f(x) = softplus(x) - ln(2)
    - f'(x) = softplus'(x)
    """

    @classmethod
    def compute(cls, x):
        return SoftPlus.compute(x) - np.log(2)
    
    @classmethod
    def compute_vector(cls, x):
        return SoftPlus.compute_vector(x) - np.log(2)

    @classmethod
    def differentiate(cls, x):
        return SoftPlus.differentiate(x)
    
    @classmethod
    def differentiate_vector(cls, x):
        return SoftPlus.differentiate_vector(x)
