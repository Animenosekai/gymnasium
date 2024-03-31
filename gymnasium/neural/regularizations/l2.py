"""
From https://towardsdatascience.com/l1-and-l2-regularization-methods-ce25e7fc831c
> Ridge regression adds “squared magnitude” of coefficient as penalty term to the loss function.
"""
from gymnasium import np
from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.regularization import Regularization
from gymnasium.neural.states import TrainingState


class L2(Regularization):
    """Ridge Regression (L2 Regularization) bias for a loss/cost function"""

    def __init__(self, l2_lambda: float) -> None:
        """
        Initialize the L2 regularization object.

        Parameters
        ----------
        l2_lambda: float
        l1_lambda: float
        """
        super().__init__()
        self.l2_lambda = l2_lambda

    @classmethod
    def factor(self, state: TrainingState):
        """
        Parameters
        ----------
        state: TrainingState
            The current state of the training session
        """
        return self.l2_lambda

    @classmethod
    def bias(self, state: TrainingState, layer: WeightedLayer):
        """
        Parameters
        ----------
        state: TrainingState
        layer: Layer
        """
        return self.factor(state) * np.sum(np.power(layer.weights, 2))


L2Regularization = L2
Ridge = L2
RidgeRegression = L2

