from gymnasium import np
from gymnasium.differentiable import Differentiable


class SoftSign(Differentiable):
    """
    A soft sign activation function
    - f(x) = x / (1 + |x|)
    - f'(x) = 1 / (1 + |x|)^2
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return x / (1 + np.abs(x))

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return 1 / np.power(1 + np.abs(x), 2)
