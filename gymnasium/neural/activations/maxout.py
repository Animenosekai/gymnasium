import numpy as np
from gymnasium.neural.activation import Activation

class MaxOut(Activation):
    """
    A maxout activation function
    - f(x) = max(x)
    - f'(x) = 1 if x = max(x) else 0
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        return np.max(x, axis=1)

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        vector = np.vectorize(lambda el: 1 if el == max(x) else 0)
        return vector(x)

Maxout = MaxOut
