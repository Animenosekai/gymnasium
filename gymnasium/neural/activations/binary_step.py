from gymnasium.differentiable import Differentiable
from gymnasium import np


class BinaryStep(Differentiable):
    """
    A binary step activation function
    - f(x) = 1 if x >= 0 else 0
    - f'(x) = 0
    """

    @classmethod
    def compute(self, x):
        return np.where(x >= 0, 1, 0)

    @classmethod
    def differentiate(cls, x):
        return 0
