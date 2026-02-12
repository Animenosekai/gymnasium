"""Stochastic Gradient Descent optimizer."""

import typing

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState, constant


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer."""

    def __init__(
        self,
        learning_rate: t.AdaptiveParameter[float, TrainingState] = 0.01,
        momentum: t.AdaptiveParameter[float, TrainingState] = 0.0,
    ) -> None:
        """
        Initialize the SGD optimizer.

        Parameters
        ----------
        learning_rate : t.AdaptiveParameter, default = 0.01
            The learning rate.
        momentum : t.AdaptiveParameter, default = 0.0
            The momentum parameter.

        """
        self.learning_rate = (
            learning_rate if callable(learning_rate) else constant(learning_rate)
        )
        self.momentum = momentum if callable(momentum) else constant(momentum)
        self.velocities: dict[typing.Hashable, t.Vector] = {}

    def compute(
        self,
        id: typing.Hashable,
        current: t.Tensor,
        gradient: t.Tensor,
        state: TrainingState,
    ) -> t.Tensor:
        """
        Perform SGD update rules.

        Parameters
        ----------
        id : typing.Hashable
            A unique identifier for the parameter.
        current : t.Tensor
            The current parameter values.
        gradient : t.Tensor
            The gradient of the loss with respect to the parameter.
        state : TrainingState
            The current training state.

        Returns
        -------
        t.Tensor
            The updated values.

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
