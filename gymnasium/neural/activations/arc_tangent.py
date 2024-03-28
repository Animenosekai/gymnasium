from gymnasium import np
from gymnasium.differentiable import Differentiable


class ArcTangent(Differentiable):
    """
    An arc tangent activation function
    - f(x) = arctan(x)
    - f'(x) = 1 / (x^2 + 1)
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return np.arctan(x)

    @classmethod
    def differentiate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return 1 / (np.power(x, 2) + 1)

    compute_vector = classmethod(compute)
    differentiate_vector = classmethod(differentiate)


ArcTan = ArcTangent
Atan = ArcTangent
atan = ArcTangent

