from gymnasium.differentiable import Differentiable
from gymnasium import np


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
        super().__init__()

    # Check note at `binary_step.py` regarding `vectorized`

    def compute(self, x):
        """
        Parameters
        ----------
        x
        cls

        Returns
        -------
        float
        """
        return self.alpha * (np.exp(x) - 1) if x < 0 else x

    def differentiate(self, x):
        """
        Parameters
        ----------
        x
        cls
        """
        return self.alpha * (np.exp(x) - 1) + self.alpha if x < 0 else 1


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
        super().__init__()

    def compute(self, x):
        """
        Parameters
        ----------
        x
        cls
        """
        return self.beta * (self.alpha * (np.exp(x) - 1) if x < 0 else x)

    def differentiate(self, x):
        """
        Parameters
        ----------
        x
        cls
        """
        return self.beta * (self.alpha if x < 0 else 1)


ScaledExponentialLU = SELU
ScaledExponentialLinearUnit = SELU

