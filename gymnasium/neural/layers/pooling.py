"""This modules defines a ``Pooling`` layer. Usually such layer is used after a convolutional layer."""

import dataclasses

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.layer import Cache, Layer
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState
from gymnasium.neural.utils.transforms import column_to_image, image_to_column


class PoolingCache(Cache):
    inputs: t.Tensor
    argmax: t.Tensor


@dataclasses.dataclass
class MaxPooling2D(Layer):
    """
    A ``Pooling`` layer extract features from a multi dimensional ``Tensor`` and map them into another one.
    This extraction is used to decrease the dimension of the input, and often used after a convolutional layer.
    """

    pool_size: tuple[int, int]
    stride: int = 1
    pad: int = 0
    cache: PoolingCache = dataclasses.field(default_factory=PoolingCache)

    def forward(self, inputs: t.Tensor):
        """
        Forward pass.

        Parameters
        ----------
        inputs: t.Tensor
        """
        N, C, H, W = inputs.shape
        out_h = int(1 + (H - self.pool_size[0]) / self.stride)
        out_w = int(1 + (W - self.pool_size[1]) / self.stride)
        # Reshape the input into a 2-d tensor
        col = image_to_column(inputs, *self.pool_size, self.stride, self.pad)
        col = col.reshape(-1, np.prod(self.pool_size))
        # Keep track of the argmax indices for manual back-propagation
        argmax = np.argmax(col, axis=1)
        out = np.max(col, axis=1)
        out = out.reshape(N, out_h + 2 * self.pad, out_w + 2 * self.pad, C).transpose(
            0,
            3,
            1,
            2,
        )
        # Save the parameters in the cache for manual back-propagation
        self.cache.inputs = inputs
        self.cache.argmax = argmax
        return out

    def backward(self, errors, state: TrainingState, optimizer: Optimizer):
        """
        Parameters
        ----------
        errors
        state: TrainingState
        optimizer: Optimizer
        """
        errors = errors.transpose(0, 2, 3, 1)
        # Initialize
        pool_size = np.prod(self.pool_size)
        dmax = nets.zeros((errors.size, pool_size))
        # Get the cache
        inputs = self.cache.inputs
        argmax = self.cache.argmax
        dmax[np.arange(argmax.size), argmax.flatten()] = errors.flatten()
        dmax = dmax.reshape(errors.shape + (pool_size,))
        dcol = dmax.reshape(dmax.shape[0] * dmax.shape[1] * dmax.shape[2], -1)
        dx = column_to_image(dcol, inputs.shape, *self.pool_size, self.stride, self.pad)
        return dx
