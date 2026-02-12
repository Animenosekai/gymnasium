from gymnasium import np
from gymnasium.differentiable import Differentiable


class ArcTangent(Differentiable):
    """
    An arc tangent activation function
    - f(x) = arctan(x)
    - f'(x) = 1 / (x^2 + 1)
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return np.arctan(x)

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return 1 / (np.power(x, 2) + 1)


ArcTan = ArcTangent
Atan = ArcTangent
atan = ArcTangent
