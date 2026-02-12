"""Dropout layer implementation."""

import dataclasses

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.layer import Cache, Layer
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState


class DropoutCache(Cache):
    """Cache for the dropout layer."""

    mask: t.Tensor


def dropout(tensor: t.Tensor, probability: float = 0.5) -> tuple[t.Tensor, t.Tensor]:
    """
    Zero elements from a ``Tensor`` with a probability ``probability``.

    Parameters
    ----------
    tensor : t.Tensor
        The input tensor.
    probability : float, default = 0.5
        The probability of zeroing an element.

    Returns
    -------
    tuple[t.Tensor, t.Tensor]
        The output tensor and the mask.

    """
    # Randomly generates number following a uniform distribution between [0, 1]
    probabilities: t.Tensor = np.random.uniform(low=0.0, high=1.0, size=tensor.shape)
    # Generate a mask of (0, 1). 0 means probabilities[index] > probability, 1 else.
    mask: t.Tensor = np.where(probabilities > probability, 0, 1)
    # Applies the mask to the tensor to get the dropout (elementwise multiplication)
    return tensor * mask, mask


@dataclasses.dataclass
class Dropout(Layer):
    """
    Applies a ``dropout`` to an input ``Tensor`` with probability ``probability``.

    The effect of this layer is to zeros elements of the incoming tensors,
    and cancel some neighbours effect / interactions from one layer to another.
    """

    probability: float = 0.5
    cache: DropoutCache = dataclasses.field(default_factory=DropoutCache)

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
        scale: float = 1 / (1 - self.probability) if self.probability < 1 else 0
        output, mask = dropout(inputs, self.probability)
        self.cache.mask = mask
        return scale * output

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
        scale: float = 1 / (1 - self.probability) if self.probability < 1 else 0
        return errors * self.cache.mask * scale
