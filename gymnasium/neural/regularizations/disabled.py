"""Disabled regularization."""

from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.regularization import Regularization
from gymnasium.neural.states import TrainingState


class Disabled(Regularization):
    """Disabled regularization."""

    def factor(self, state: TrainingState) -> int:
        """
        Return the regularization factor.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        Returns
        -------
        int
            The regularization factor (0).

        """
        return 0

    def bias(self, state: TrainingState, layer: WeightedLayer) -> int:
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
        int
            The regularization bias (0).

        """
        return 0


NoRegularization = Disabled
NoRegularizer = Disabled
