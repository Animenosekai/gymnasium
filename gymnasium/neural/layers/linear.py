"""Linear layers are widely used either for Dense Neural Module or Convolutional Neural Module, to cite the most
popular. The architecture is made of two sets of ``neurons`` a.k.a ``perceptrons``, all connected with weights and biases.
"""

import dataclasses
import typing
import uuid

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.layer import Cache, WeightedLayer
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState


class LinearCache(Cache):
    inputs: t.Tensor


@dataclasses.dataclass
class Linear(WeightedLayer):
    """A linear layer is a layer that applies a linear transformation to the incoming data."""

    cache: LinearCache = dataclasses.field(default_factory=LinearCache, init=False)

    def __init__(
        self,
        in_features_or_weights: int | t.Tensor | None = None,
        out_features_or_biases: int | t.Tensor | None = None,
        id: typing.Hashable | None = None,
        *,
        weights: t.Tensor | None = None,
        biases: t.Tensor | None = None,
    ) -> None:
        """Supports:
        - Linear(in_features, out_features)
        - Linear(weights=w, biases=b)
        - Linear(w, b)
        """
        if weights is not None:
            self.weights = weights
            self.biases = biases
        elif isinstance(in_features_or_weights, int | np.integer):
            if not isinstance(out_features_or_biases, int | np.integer):
                msg = "If in_features is an integer, out_features must also be an integer."
                raise ValueError(
                    msg,
                )
            mu: float = 2 / in_features_or_weights
            self.weights = np.random.normal(
                mu,
                np.sqrt(mu),
                (in_features_or_weights, out_features_or_biases),
            )
            self.biases = np.zeros((out_features_or_biases,))
        else:
            self.weights = in_features_or_weights
            self.biases = out_features_or_biases

        # Initialize remaining fields
        self.id_val = id or uuid.uuid4()
        self.cache = LinearCache()

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        """Parameters
        ----------
        inputs: t.Tensor

        """
        # Keep track of inputs for naive back-propagation
        self.cache.inputs = inputs
        return np.dot(inputs, self.weights) + self.biases

    def backward(
        self,
        errors: t.Tensor,
        state: TrainingState,
        optimizer: Optimizer,
    ) -> t.Tensor:
        """Parameters
        ----------
        errors
        state: TrainingState
        optimizer: Optimizer

        """
        normalization: float = 1 / errors.shape[0]  # Normalize by the batch_size
        # Compute the gradients
        dw: t.Tensor = normalization * np.dot(self.cache.inputs.T, errors)
        db: t.Tensor = normalization * np.sum(errors, axis=0)
        # Save the parameters' gradient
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
        # Return the new downstream gradient
        return np.dot(errors, self.weights.T)
