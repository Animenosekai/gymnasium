"""Regularization base class."""

import abc

from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.states.training import TrainingState


class Regularization(abc.ABC):
    """A loss regularization method."""

    @abc.abstractmethod
    def factor(self, state: TrainingState) -> float:
        """
        Compute the regularization factor.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        Returns
        -------
        float
            The regularization factor.

        """
        raise NotImplementedError

    @abc.abstractmethod
    def bias(self, state: TrainingState, layer: WeightedLayer) -> float:
        """
        Compute the regularization bias for a layer.

        Parameters
        ----------
        state : TrainingState
            The current training state.
        layer : WeightedLayer
            The layer to compute the bias for.

        Returns
        -------
        float
            The regularization bias.

        """
        raise NotImplementedError

    def __call__(self, state: TrainingState, layer: WeightedLayer) -> float:
        """
        Compute the regularization bias for a layer (shortcut).

        Parameters
        ----------
        state : TrainingState
            The current training state.
        layer : WeightedLayer
            The layer to compute the bias for.

        Returns
        -------
        float
            The regularization bias.

        """
        return self.bias(state, layer)


RegularizationMethod = type[Regularization] | Regularization
