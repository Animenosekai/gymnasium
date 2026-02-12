"""Convolutional layers implementation."""

import dataclasses
import warnings

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.activations import ActivationFunction, Identity
from gymnasium.neural.layer import Cache, WeightedLayer
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState
from gymnasium.neural.utils.transforms import column_to_image, image_to_column


class ConvolutionalCache(Cache):
    """Cache for the convolutional layer."""

    x: t.Vector
    x_col: t.Vector
    weight_col: t.Vector


@dataclasses.dataclass
class Convolutional2D(WeightedLayer):
    """
    Convolutional Neural Networks (CNN) 2D layer.

    Convolutional Neural Networks (CNN) are a class of Neural Networks that uses
    convolutional filters. Their particularity is their ability to synthesize
    information and learn spatial features. They are mainly used in Image Analysis,
    but are also known as *sliding windows* in Natural Language Processing (NLP).
    ``Conv2d`` network applies a 2D convolution on a 4D tensor.
    """

    stride: int = 1
    pad: int = 0
    cache: ConvolutionalCache = dataclasses.field(default_factory=ConvolutionalCache)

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
        fn, _, fh, fw = self.weights.shape
        n, _, h, w = inputs.shape
        if (h + 2 * self.pad - fh) % self.stride != 0 or (
            w + 2 * self.pad - fw
        ) % self.stride != 0:
            warnings.warn(
                "Convolution stride does not evenly divide input dimensions; "
                "output size will be truncated.",
                RuntimeWarning,
                stacklevel=2,
            )
        out_h = int((h + 2 * self.pad - fh) // self.stride) + 1
        out_w = int((w + 2 * self.pad - fw) // self.stride) + 1
        # Convolution
        col = image_to_column(inputs, fh, fw, self.stride, self.pad)
        col_weight = self.weights.reshape(fn, -1).T
        # Linear computation
        out = np.dot(col, col_weight) + self.biases
        out = out.reshape(n, out_h, out_w, -1).transpose(0, 3, 1, 2)
        # Save in the cache for manual back propagation
        self.cache.x = inputs
        self.cache.x_col = col
        self.cache.weight_col = col_weight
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
        fn, c, fh, fw = self.weights.shape
        dout = errors.transpose(0, 2, 3, 1).reshape(-1, fn)
        # Parameters gradient
        db = np.sum(dout, axis=0)
        dw_col = np.dot(self.cache.x_col.T, dout)
        dw = dw_col.transpose(1, 0).reshape(fn, c, fh, fw)
        # Downstream gradient
        dcol = np.dot(dout, self.cache.weight_col.T)
        dx = column_to_image(dcol, self.cache.x.shape, fh, fw, self.stride, self.pad)
        # Save the gradients
        self.weights = optimizer.compute(
            self.generate_id("weight"),
            self.weights,
            dw,
            state,
        )
        self.biases = optimizer.compute(
            self.generate_id("bias"),
            self.biases,
            db,
            state,
        )
        return dx

    @classmethod
    def generate(
        cls,
        num_inputs: int,
        num_outputs: int,
        filter_size: tuple[int, ...],
        stride: int = 1,
        pad: int = 0,
        activation: ActivationFunction = Identity,
    ) -> "Convolutional2D":
        """
        Generate a convolutional layer with random weights.

        Parameters
        ----------
        num_inputs : int
            The number of input channels.
        num_outputs : int
            The number of output channels.
        filter_size : tuple[int, ...]
            The size of the filter.
        stride : int, default = 1
            The stride of the convolution.
        pad : int, default = 0
            The padding of the convolution.
        activation : ActivationFunction, default = Identity
            The activation function to use.

        Returns
        -------
        Convolutional2D
            The generated convolutional layer.

        """
        bound = 1 / (num_inputs * np.prod(filter_size) or 1)
        return Convolutional2D(
            np.random.uniform(-bound, bound, (num_outputs, num_inputs, *filter_size)),
            np.zeros((num_outputs,)),
            activation=activation,
            stride=stride,
            pad=pad,
        )


Conv2D = Convolutional2D
