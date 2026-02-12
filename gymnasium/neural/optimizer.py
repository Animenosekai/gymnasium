"""Optimizer base class."""

import abc
import typing

from gymnasium import typed as t
from gymnasium.neural.states.training import TrainingState


class Optimizer(abc.ABC):
    """Base class for all optimizers."""

    @abc.abstractmethod
    def compute(
        self,
        id: typing.Hashable,
        current: t.Tensor,
        gradient: t.Tensor,
        state: TrainingState,
    ) -> t.Tensor:
        """
        Compute the updated parameter values.

        Parameters
        ----------
        id : typing.Hashable
            A unique identifier for the parameter.
            This is used to keep track of the parameter throughout the training process.
        current : t.Tensor
            The current parameter values.
        gradient : t.Tensor
            The gradient of the loss with respect to the parameter.
        state : TrainingState
            The current training state.

        Returns
        -------
        t.Tensor
            The updated parameter values.

        """
        return current
