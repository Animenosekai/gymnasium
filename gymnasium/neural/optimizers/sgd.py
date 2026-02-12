"""Stochastic Gradient Descent is a popular optimizer for machine learning purposes."""

import typing

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState, constant


class SGD(Optimizer):
    def __init__(
        self,
        learning_rate: t.AdaptiveParameter[float, TrainingState] = 0.01,
        momentum: t.AdaptiveParameter[float, TrainingState] = 0.0,
    ) -> None:
        """
        Parameters
        ----------
        learning_rate: t.AdaptiveParameter, default = 0.01
        momentum: t.AdaptiveParameter, default = 0.0
        """
        self.learning_rate = (
            learning_rate if callable(learning_rate) else constant(learning_rate)
        )
        self.momentum = momentum if callable(momentum) else constant(momentum)
        self.velocities: typing.Dict[typing.Hashable, t.Vector] = {}

    def compute(
        self,
        id: typing.Hashable,
        current: t.Tensor,
        gradient: t.Tensor,
        state: TrainingState,
    ) -> t.Tensor:
        """
        Parameters
        ----------
        id: Hashable
        current: t.Tensor
        gradient: t.Tensor
        state: TrainingState

        Returns
        -------
        t.Tensor
        """
        try:
            velocity = self.velocities[id]
        except KeyError:
            velocity = np.zeros_like(current)
        velocity = (
            self.momentum(state) * velocity - self.learning_rate(state) * gradient
        )
        self.velocities[id] = velocity
        return current + velocity
