"""This modules defines a ``Pooling`` layer. Usually such layer is used after a convolutional layer."""

"""Pooling layers implementation."""

import dataclasses

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.layer import Cache, Layer
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState
from gymnasium.neural.utils.transforms import column_to_image, image_to_column


class PoolingCache(Cache):
    """Cache for the pooling layer."""

    inputs: t.Tensor
    argmax: t.Tensor


@dataclasses.dataclass
class MaxPooling2D(Layer):
    """
    Max pooling 2D layer.

    A ``Pooling`` layer extract features from a multi dimensional ``Tensor`` and
    map them into another one. This extraction is used to decrease the dimension
    of the input, and often used after a convolutional layer.
    """

    pool_size: tuple[int, int]
    stride: int = 1
    pad: int = 0
    cache: PoolingCache = dataclasses.field(default_factory=PoolingCache)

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
        n, c, h, w = inputs.shape
        out_h = int(1 + (h - self.pool_size[0]) / self.stride)
        out_w = int(1 + (w - self.pool_size[1]) / self.stride)
        # Reshape the input into a 2-d tensor
        col = image_to_column(inputs, *self.pool_size, self.stride, self.pad)
        col = col.reshape(-1, np.prod(self.pool_size))
        # Keep track of the argmax indices for manual back-propagation
        argmax = np.argmax(col, axis=1)
        out = np.max(col, axis=1)
        out = out.reshape(n, out_h + 2 * self.pad, out_w + 2 * self.pad, c).transpose(
            0,
            3,
            1,
            2,
        )
        # Save the parameters in the cache for manual back-propagation
        self.cache.inputs = inputs
        self.cache.argmax = argmax
        return out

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
        errors = errors.transpose(0, 2, 3, 1)
        # Initialize
        pool_size = np.prod(self.pool_size)
        dmax = np.zeros((errors.size, pool_size))
        # Get the cache
        inputs = self.cache.inputs
        argmax = self.cache.argmax
        dmax[np.arange(argmax.size), argmax.flatten()] = errors.flatten()
        dmax = dmax.reshape((*errors.shape, pool_size))
        dcol = dmax.reshape(dmax.shape[0] * dmax.shape[1] * dmax.shape[2], -1)
        return column_to_image(
            dcol,
            inputs.shape,
            *self.pool_size,
            self.stride,
            self.pad,
        )
