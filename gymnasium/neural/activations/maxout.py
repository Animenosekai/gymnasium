from gymnasium import np
from gymnasium.differentiable import Differentiable


class MaxOut(Differentiable):
    """
    A maxout activation function
    - f(x) = max(x)
    - f'(x) = 1 if x = max(x) else 0
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return np.max(x, axis=1)

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        maximum = np.max(x, axis=1)
        return np.where(x == maximum, 1, 0)


Maxout = MaxOut

