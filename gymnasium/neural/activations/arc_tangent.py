import numpy as np
from gymnasium.neural.activation import Activation

class ArcTangent(Activation):
    """
    An arc tangent activation function
    - f(x) = arctan(x)
    - f'(x) = 1 / (x^2 + 1)
    """

    @classmethod
    def activate(cls, x):
        return np.arctan(x)

    @classmethod
    def derivative(cls, x):
        return 1 / (np.power(x, 2) + 1)

ArcTan = ArcTangent
Atan = ArcTangent
atan = ArcTangent
