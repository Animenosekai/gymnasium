from gymnasium import np
from gymnasium.differentiable import Differentiable


class MaxOut(Differentiable):
    """
    A maxout activation function
    - f(x) = max(x)
    - f'(x) = 1 if x = max(x) else 0
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return np.max(x, axis=1)

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        maximum = np.max(x, axis=1)
        return np.where(x == maximum, 1, 0)


Maxout = MaxOut
