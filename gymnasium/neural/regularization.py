"""
From https://towardsdatascience.com/over-fitting-and-regularization-64d16100f45c
> Regularization basically adds the penalty as model complexity increases.
> Regularization parameter (lambda) penalizes all the parameters except
> intercept so that model generalizes the data and won't overfit.
"""

import abc
import typing

from gymnasium.neural.layer import WeightedLayer
from gymnasium.neural.states import TrainingState


class Regularization(abc.ABC):
    """
    A loss regularization method

    Raises
    ------
    NotImplementedError
    """

    @abc.abstractmethod
    def factor(self, state: TrainingState) -> float:
        """
        Parameters
        ----------
        state: State | TrainingState

        Raises
        ------
        NotImplementedError
        """
        raise NotImplementedError

    @abc.abstractmethod
    def bias(self, state: TrainingState, layer: WeightedLayer) -> float:
        """
        Parameters
        ----------
        state: State | TrainingState
        layer: Layer

        Raises
        ------
        NotImplementedError
        """
        raise NotImplementedError

    __call__ = bias


RegularizationMethod = typing.Union[Regularization, type[Regularization]]
