from gymnasium import np
from gymnasium.differentiable import Differentiable


class BentIdentity(Differentiable):
    """
    A bent identity activation function
    - f(x) = ((sqrt(x^2 + 1) - 1) / 2) + x
    - f'(x) = (x / (2 * sqrt(x^2 + 1))) + 1
    """

    def compute(self, x):
        return (np.sqrt(np.power(x, 2) + 1) - 1) / 2 + x

    def differentiate(self, x):
        return x / (2 * np.sqrt(np.power(x, 2) + 1)) + 1
