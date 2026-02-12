"""Adagrad optimizer."""

import typing

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState, constant


class AdaGrad(Optimizer):
    """
    Adagrad optimizer.

    More sophisticated version of ``SGD``, with learning rate decay.
    """

    def __init__(
        self,
        learning_rate: t.AdaptiveParameter[float, TrainingState] = 0.01,
        epsilon: t.AdaptiveParameter[float, TrainingState] = 1e-08,
    ) -> None:
        """
        Initialize the Adagrad optimizer.

        Parameters
        ----------
        learning_rate : t.AdaptiveParameter, default = 0.01
            The learning rate.
        epsilon : t.AdaptiveParameter, default = 1e-08
            The epsilon parameter.

        """
        self.learning_rate = (
            learning_rate if callable(learning_rate) else constant(learning_rate)
        )
        self.epsilon = epsilon if callable(epsilon) else constant(epsilon)
        self.decays: dict[typing.Hashable, t.Vector] = {}

    def compute(
        self,
        id: typing.Hashable,
        current: t.Vector,
        gradient: t.Vector,
        state: TrainingState,
    ) -> t.Vector:
        """
        Perform Adagrad update rules.

        Parameters
        ----------
        id : Hashable
            A unique identifier for the parameter.
            This is used to keep track of the parameter throughout the training process.
        current : t.Vector
            The current parameter values.
        gradient : t.Vector
            The gradient of the loss with respect to the parameter.
        state : TrainingState
            The current training state.

        Returns
        -------
        t.Vector
            The updated values.

        """
        try:
            decay = self.decays[id] ** 2
        except KeyError:
            decay = np.zeros_like(current)
        self.decays[id] = decay
        return (
            self.learning_rate(state)
            * gradient
            / (np.sqrt(decay) + self.epsilon(state))
        )
