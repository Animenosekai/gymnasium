"""
From https://towardsdatascience.com/l1-and-l2-regularization-methods-ce25e7fc831c
> Lasso Regression (Least Absolute Shrinkage and Selection Operator)
> adds “absolute value of magnitude” of coefficient as penalty term
> to the loss function.
"""

from gymnasium import np
from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.regularization import Regularization
from gymnasium.neural.states import TrainingState


class L1(Regularization):
    """Lasso Regression (L1 Regularization) bias for a loss/cost function"""

    def __init__(self, l1_lambda: float) -> None:
        """
        Initialize the L1 regularization object.

        Parameters
        ----------
        l1_lambda: float
        """
        super().__init__()
        self.l1_lambda = l1_lambda

    @classmethod
    def factor(self, state: TrainingState):
        """
        Parameters
        ----------
        state: TrainingState
            The current state of the training session
        """
        return self.l1_lambda

    @classmethod
    def bias(self, state: TrainingState, layer: WeightedLayer):
        """
        Parameters
        ----------
        state: TrainingState
        layer: Layer | WeightedLayer
        """
        return self.factor(state) * np.sum(np.absolute(layer.weights))


L1Regularization = L1
Lasso = L1
LassoRegression = L1
