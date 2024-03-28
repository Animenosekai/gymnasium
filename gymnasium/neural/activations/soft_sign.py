import numpy as np
from gymnasium.differentiable import Differentiable


class SoftSign(Differentiable):
    """
    A soft sign activation function
    - f(x) = x / (1 + |x|)
    - f'(x) = 1 / (1 + |x|)^2
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return x / (1 + np.abs(x))
    
    compute_vector = classmethod(compute)

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return 1 / np.power(1 + np.abs(x), 2)

    differentiate_vector = classmethod(differentiate)