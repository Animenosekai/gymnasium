import abc
import typing

from gymnasium import typed as t
from gymnasium.neural.states import TrainingState


class Optimizer(abc.ABC):
    @abc.abstractmethod
    def compute(
        self,
        id: typing.Hashable,
        current: t.Vector,
        gradient: t.Vector,
        state: TrainingState,
    ) -> t.Vector:
        """
        Parameters
        ----------
        id: Hashable
            A unique identifier for the parameter.
            This is used to keep track of the parameter throughout the training process.
        current: t.Vector
            The current parameter values.
        gradient: t.Vector
            The gradient of the loss with respect to the parameter.
        state: TrainingState
            The current training state.

        Returns
        -------
        t.Vector
        """
        return current

