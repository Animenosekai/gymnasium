from gymnasium.neural.activation import Activation, vectorized
import numpy as np

class BinaryStep(Activation):
    """
    A binary step activation function
    - f(x) = 1 if x >= 0 else 0
    - f'(x) = 0
    """

    # TODO
    # `vectorized` helps only runing the operation once for the whole array
    # Another way to implement this would be with two passes :
    # x[x >= 0] = 1
    # x[x < 0] = 0
    @classmethod
    @vectorized
    def activate(self, x):
        return 1 if x >= 0 else 0

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        return np.zeros(x.shape[0])
