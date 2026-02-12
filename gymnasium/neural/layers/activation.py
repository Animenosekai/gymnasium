"""Activation layer implementation."""

import dataclasses

from gymnasium import typed as t
from gymnasium.neural.activations import ActivationFunction
from gymnasium.neural.layer import Cache, Layer
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState


class ActivationCache(Cache):
    """Cache for the activation layer."""

    inputs: t.Tensor


@dataclasses.dataclass
class ActivationLayer(Layer):
    """An activation layer."""

    activation: ActivationFunction
    cache: ActivationCache = dataclasses.field(default_factory=ActivationCache)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        """
        Perform the forward pass.

        Parameters
        ----------
        inputs : t.Tensor
            The input tensor.

        Returns
        -------
        t.Tensor
            The output tensor.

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
        Perform the backward pass.

        Parameters
        ----------
        errors : t.Tensor
            The error tensor from the next layer.
        state : TrainingState
            The current training state.
        optimizer : Optimizer
            The optimizer to use for updates.

        Returns
        -------
        t.Tensor
            The error tensor for the previous layer.

        """
        inputs: t.Tensor = self.cache.inputs
        return self.activation.differentiate(inputs) * errors
