import numpy as np
from gymnasium.neural.activation import Activation

class ELU(Activation):
    """
    An exponential linear unit activation function
    - f(x) = alpha * (e^x - 1) if x < 0 else x
    - f'(x) = f(x) + alpha if x < 0 else 1
    """

    def __init__(self, alpha: float) -> None:
        """
        Parameters
        ----------
        alpha: float
        """
        self.alpha = alpha
        super().__init__()

    def activate(self, x):
        """
        Parameters
        ----------
        x
        cls
        """
        return self.alpha * (np.exp(x) - 1) if x < 0 else x
    
    def derivative(self, x):
        """
        Parameters
        ----------
        x
        cls
        """
        return self.activate(x) + self.alpha if x < 0 else 1


ExponentialLU = ELU
ExponentialLinearUnit = ELU


class SELU(Activation):
    """
    A scaled exponential linear unit activation function
    - f(x) = beta * (alpha * (e^x - 1) if x < 0 else x)
    - f'(x) = beta * (alpha if x < 0 else 1)
    """

    def __init__(self, alpha: float, beta: float) -> None:
        """
        Parameters
        ----------
        alpha: float
        beta: float
        """
        self.alpha = alpha
        self.beta = beta
        super().__init__()
    
    def activate(self, x):
        """
        Parameters
        ----------
        x
        cls
        """
        return self.beta * (self.alpha * (np.exp(x) - 1) if x < 0 else x)

    def derivative(self, x):
        """
        Parameters
        ----------
        x
        cls
        """
        return self.beta * (self.alpha if x < 0 else 1)

ScaledExponentialLU = SELU
ScaledExponentialLinearUnit = SELU