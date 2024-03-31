import dataclasses

from gymnasium import typed as t
from gymnasium.neural.activations import ActivationFunction
from gymnasium.neural.layer import Cache, Layer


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

    def backward(self, errors, state, optimizer):
        """
        Parameters
        ----------
        errors
        state
        optimizer
        """
        inputs = self.cache.inputs
        return self.activation.differentiate(inputs) * errors

