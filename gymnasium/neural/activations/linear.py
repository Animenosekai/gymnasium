from gymnasium.neural.activation import Activation

class Linear(Activation):
    """
    A linear activation function
    - f(x) = x
    - f'(x) = 1

    Note: This does not work well with neural networks.
    """

    @classmethod
    def activate(cls, x):
        return x

    @classmethod
    def derivative(cls, x):
        return 1
