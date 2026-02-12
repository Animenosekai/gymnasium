import typing

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState, constant


class Adam(Optimizer):
    """
    Uses the Adam update rule, which incorporates moving averages of both the
    gradient and its square and a bias correction term.
    """

    def __init__(
        self,
        learning_rate: t.AdaptiveParameter[float, TrainingState] = 0.001,
        beta1: t.AdaptiveParameter[float, TrainingState] = 0.9,
        beta2: t.AdaptiveParameter[float, TrainingState] = 0.999,
        epsilon: t.AdaptiveParameter[float, TrainingState] = 1e-08,
    ) -> None:
        """
        Parameters
        ----------
        learning_rate: t.AdaptiveParameter, default = 0.01
        beta1: t.AdaptiveParameter, default = 0.9
        """
        self.learning_rate = (
            learning_rate if callable(learning_rate) else constant(learning_rate)
        )
        self.beta1 = beta1 if callable(beta1) else constant(beta1)
        self.beta2 = beta2 if callable(beta2) else constant(beta2)
        self.epsilon = epsilon if callable(epsilon) else constant(epsilon)
        self.velocities: dict[typing.Hashable, t.Vector] = {}
        self.momentum: dict[typing.Hashable, t.Vector] = {}
        self.t = 0

    def compute(
        self,
        id: typing.Hashable,
        current: t.Tensor,
        gradient: t.Tensor,
        state: TrainingState,
    ) -> t.Tensor:
        self.t += 1
        velocity: t.Tensor = self.velocities.get(id, np.zeros_like(current))
        momentum: t.Tensor = self.momentum.get(id, np.zeros_like(current))

        learning_rate: float = self.learning_rate(state)
        beta1: float = self.beta1(state)
        beta2: float = self.beta2(state)
        epsilon: float = self.epsilon(state)

        # iter
        momentum = beta1 * momentum + (1 - beta1) * gradient
        momentum_t: t.Tensor = momentum / (1 - beta1**self.t)
        velocity = beta2 * velocity + (1 - beta2) * gradient**2
        velocity_t: t.Tensor = velocity / (1 - beta2**self.t)
        # Update the cache
        self.velocities[id] = velocity
        self.momentum[id] = momentum
        return current - learning_rate * momentum_t / (np.sqrt(velocity_t) + epsilon)
