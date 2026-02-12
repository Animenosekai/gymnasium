from gymnasium import np
from gymnasium.differentiable import Differentiable


class HyperbolicTangent(Differentiable):
    """
    A hyperbolic tangent activation function
    - f(x) = tanh(x)
    - f'(x) = 1 - f(x)^2
    """

    def compute(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return np.tanh(x)

    def differentiate(self, x):
        """
        Parameters
        ----------
        self
        x
        """
        return 1 - np.power(self.compute(x), 2)


TanH = HyperbolicTangent
Tanh = HyperbolicTangent
tanh = HyperbolicTangent


class TanhExp(Differentiable):
    """
    A tanh exponential activation function
    - f(x) = tanh(e^x)
    - f'(x) = sech^2(e^x) * e^x
    """

    def compute(self, x):
        return np.tanh(np.exp(x))

    def differentiate(self, x):
        return np.power(1 / np.cosh(np.exp(x)), 2) * np.exp(x)


TanhExponential = TanhExp
TanhE = TanhExp
HyperbolicTangetExponential = TanhExp
