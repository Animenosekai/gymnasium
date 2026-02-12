"""L2 regularization."""

from gymnasium import np
from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.regularization import Regularization
from gymnasium.neural.states import TrainingState


class L2(Regularization):
    """
    Ridge Regression (L2 Regularization) bias for a loss/cost function.

    From https://towardsdatascience.com/l1-and-l2-regularization-methods-ce25e7fc831c
    Ridge regression adds “squared magnitude” of coefficient as penalty term
    to the loss function.
    """

    def __init__(self, l2_lambda: float) -> None:
        """
        Initialize the L2 regularization object.

        Parameters
        ----------
        l2_lambda : float
            The lambda parameter for L2 regularization.

        """
        super().__init__()
        self.l2_lambda = l2_lambda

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
        return self.l2_lambda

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
        return self.factor(state) * np.sum(np.power(layer.weights, 2))


L2Regularization = L2
Ridge = L2
RidgeRegression = L2
