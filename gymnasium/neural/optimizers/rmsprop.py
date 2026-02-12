"""RMSProp optimizer."""

import typing

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState, constant


class RMSProp(Optimizer):
    """
    RMSProp optimizer.

    Uses the RMSProp update rule, which uses a moving average of squared gradient
    values to set adaptive per-parameter learning rates.
    """

    def __init__(
        self,
        learning_rate: t.AdaptiveParameter[float, TrainingState] = 0.01,
        decay: t.AdaptiveParameter[float, TrainingState] = 0.99,
        epsilon: t.AdaptiveParameter[float, TrainingState] = 1e-08,
    ) -> None:
        """
        Initialize the RMSProp optimizer.

        Parameters
        ----------
        learning_rate : t.AdaptiveParameter, default = 0.01
            The learning rate.
        decay : t.AdaptiveParameter, default = 0.99
            The decay parameter.
        epsilon : t.AdaptiveParameter, default = 1e-08
            The epsilon parameter.

        """
        self.learning_rate = (
            learning_rate if callable(learning_rate) else constant(learning_rate)
        )
        self.decay = decay if callable(decay) else constant(decay)
        self.epsilon = epsilon if callable(epsilon) else constant(epsilon)
        self.velocities: dict[typing.Hashable, t.Vector] = {}

    def compute(
        self,
        id: typing.Hashable,
        current: t.Tensor,
        gradient: t.Tensor,
        state: TrainingState,
    ) -> t.Tensor:
        """
        Perform RMSProp update rules.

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
        velocity = self.decay(state) * velocity + (1 - self.decay(state)) * gradient**2
        self.velocities[id] = velocity
        return current - self.learning_rate(state) * gradient / (
            np.sqrt(velocity) + self.epsilon(state)
        )
