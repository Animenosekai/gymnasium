from gymnasium.neural.activation import Activation


class Identity(Activation):
    """
    An identity activation function
    - f(x) = x
    - f'(x) = 1

    Note: This does not work well with neural networks.
    """

    @classmethod
    def activate(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return x

    @classmethod
    def derivative(cls, x):
        """
        Parameters
        ----------
        cls
        x
        """
        return 1

