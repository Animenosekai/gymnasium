"""L1 regularization."""

from gymnasium import np
from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.regularization import Regularization
from gymnasium.neural.states import TrainingState


class L1(Regularization):
    """
    Lasso Regression (L1 Regularization) bias for a loss/cost function.

    From https://towardsdatascience.com/l1-and-l2-regularization-methods-ce25e7fc831c
    Lasso Regression (Least Absolute Shrinkage and Selection Operator)
    adds “absolute value of magnitude” of coefficient as penalty term
    to the loss function.
    """

    def __init__(self, l1_lambda: float) -> None:
        """
        Initialize the L1 regularization object.

        Parameters
        ----------
        l1_lambda : float
            The lambda parameter for L1 regularization.

        """
        super().__init__()
        self.l1_lambda = l1_lambda

    def factor(self, state: TrainingState) -> float:
        """
        Return the regularization factor.

        Parameters
        ----------
        state : TrainingState
            The current state of the training session.

        Returns
        -------
        float
            The regularization factor.

        """
        return self.l1_lambda

    def bias(self, state: TrainingState, layer: WeightedLayer) -> np.Tensor:
        """
        Return the regularization bias.

        Parameters
        ----------
        state : TrainingState
            The current training state.
        layer : WeightedLayer
            The layer to compute the bias for.

        Returns
        -------
        np.Tensor
            The regularization bias.

        """
        return self.factor(state) * np.sum(np.absolute(layer.weights))


L1Regularization = L1
Lasso = L1
LassoRegression = L1
