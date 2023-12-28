from gymnasium.neural.activation import Activation

class BinaryStep(Activation):
    """
    A binary step activation function
    - f(x) = 1 if x >= 0 else 0
    - f'(x) = 0
    """

    @classmethod
    def activate(cls, x):
        return 1 if x >= 0 else 0

    @classmethod
    def derivative(cls, x):
        return 0
