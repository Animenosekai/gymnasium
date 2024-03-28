import numpy as np
from gymnasium.differentiable import Differentiable

class MaxOut(Differentiable):
    """
    A maxout activation function
    - f(x) = max(x)
    - f'(x) = 1 if x = max(x) else 0
    """

    @classmethod
    def compute(cls, x):
        return np.max(x, axis=1)
    
    compute_vector = classmethod(compute)

    @classmethod
    def differentiate(cls, x):
        vector = np.vectorize(lambda el: 1 if el == max(x) else 0)
        return vector(x)
    
    differentiate_vector = classmethod(differentiate)

Maxout = MaxOut
