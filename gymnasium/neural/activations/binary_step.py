from gymnasium import np
from gymnasium.differentiable import Differentiable


class BinaryStep(Differentiable):
    """
    A binary step activation function
    - f(x) = 1 if x >= 0 else 0
    - f'(x) = 0
    """

    def compute(self, x):
        return np.where(x >= 0, 1, 0)

    def differentiate(self, x) -> int:
        return 0
