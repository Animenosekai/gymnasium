import dataclasses

from gymnasium import typed as t
from gymnasium.neural.activations import ActivationFunction
from gymnasium.neural.layer import Cache, Layer
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState


class ActivationCache(Cache):
    inputs: t.Tensor


@dataclasses.dataclass
class ActivationLayer(Layer):
    """An activation layer"""

    activation: ActivationFunction
    cache: ActivationCache = dataclasses.field(default_factory=ActivationCache)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        """
        Parameters
        ----------
        inputs: t.Tensor

        Returns
        -------
        t.Tensor
        """
        self.cache.inputs = inputs
        return self.activation.compute(inputs)

    def backward(
        self,
        errors: t.Tensor,
        state: TrainingState,
        optimizer: Optimizer,
    ) -> t.Tensor:
        """
        Parameters
        ----------
        errors: t.Tensor
        state: TrainingState
        optimizer: Optimizer

        Returns
        -------
        t.Tensor
        """
        inputs: t.Tensor = self.cache.inputs
        return self.activation.differentiate(inputs) * errors
