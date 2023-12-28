from gymnasium.neural.activation import Activation

class MaxOut(Activation):
    """
    A maxout activation function
    - f(x) = max(x)
    - f'(x) = 1 if x = max(x) else 0
    """

    @classmethod
    def activate(cls, x):
        return max(x)

    @classmethod
    def derivative(cls, x):
        return 1 if x == max(x) else 0

Maxout = MaxOut
