from gymnasium import np
from gymnasium.differentiable import Differentiable


class BentIdentity(Differentiable):
    """
    A bent identity activation function
    - f(x) = ((sqrt(x^2 + 1) - 1) / 2) + x
    - f'(x) = (x / (2 * sqrt(x^2 + 1))) + 1
    """

    @classmethod
    def compute(cls, x):
        return (np.sqrt(np.power(x, 2) + 1) - 1) / 2 + x

    @classmethod
    def differentiate(cls, x):
        return x / (2 * np.sqrt(np.power(x, 2) + 1)) + 1
