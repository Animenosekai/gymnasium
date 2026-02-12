from gymnasium import np
from gymnasium.differentiable import Differentiable


class ELU(Differentiable):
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

    def compute(self, x):
        """
        Parameters
        ----------
        x
        self

        Returns
        -------
        float
        """
        return np.where(x < 0, self.alpha * (np.exp(x) - 1), x)

    def differentiate(self, x):
        """
        Parameters
        ----------
        x
        self
        """
        return np.where(x < 0, self.alpha * (np.exp(x) - 1) + self.alpha, 1)


ExponentialLU = ELU
ExponentialLinearUnit = ELU


class SELU(Differentiable):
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

    def compute(self, x):
        """
        Parameters
        ----------
        x
        self
        """
        return np.where(x < 0, self.beta * self.alpha * (np.exp(x) - 1), self.beta * x)

    def differentiate(self, x):
        """
        Parameters
        ----------
        x
        self
        """
        return np.where(x < 0, self.beta * self.alpha, self.beta)


ScaledExponentialLU = SELU
ScaledExponentialLinearUnit = SELU
