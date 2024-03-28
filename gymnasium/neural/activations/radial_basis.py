import numpy as np
from gymnasium.differentiable import Differentiable

class RadialBasis(Differentiable):
    """
    A radial basis activation function
    - f(x) = e^(-x^2)
    - f'(x) = -2 * x * e^(-x^2)
    """

    @classmethod
    def compute(cls, x):
        return np.exp(-np.power(x, 2))
    
    compute_vector = classmethod(compute)

    @classmethod
    def differentiate(cls, x):
        return -2 * x * np.exp(-np.power(x, 2))

    differentiate_vector = classmethod(differentiate)