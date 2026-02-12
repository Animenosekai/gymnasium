"""What is a layer?
================
A layer is a collection of neurons. The inputs to a layer are passed as
inputs to each neuron in the layer. The outputs of the neurons in the layer
are the outputs of the layer.
"""

import abc
import dataclasses
import typing
import uuid

from gymnasium import np
from gymnasium import typed as t

# from gymnasium.neural.activations import ActivationFunction, Identity
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states import TrainingState


class Cache:
    def __getattribute__(self, name: str) -> typing.Any:
        """Parameters
        ----------
        name: str

        Raises
        ------
        AttributeError

        """
        data = super().__getattribute__(name)
        if data is None:
            msg = f"Cache has no attribute '{name}'. Did you forget to call `forward`? Are you asking for the same attribute twice?"
            raise AttributeError(
                msg,
            )
        setattr(self, name, None)
        return data


class Layer(abc.ABC):
    """A layer of neurons in a neural network"""

    def __init__(
        self,
        id: typing.Hashable | None = None,
        *args: typing.Any,
        **kwargs: typing.Any,
    ) -> None:
        """Parameters
        ----------
        id: Hashable, default = None
        args
        kwargs

        """
        super().__init__(*args, **kwargs)
        self.id_val: typing.Hashable = id or uuid.uuid4()

    @abc.abstractmethod
    def forward(self, inputs: t.Tensor) -> t.Tensor:
        """Compute the output of the layer.

        Parameters
        ----------
        inputs: t.Tensor
            The input to the layer. Each input is a vector of different features.

        Returns
        -------
        t.Tensor
        t.Vector
        np.ndarray
            The output of the layer.

        """
        raise NotImplementedError

    def __call__(self, inputs: t.Tensor) -> t.Tensor:
        """Compute the output of the layer.

        Parameters
        ----------
        inputs: t.Tensor
            The input to the layer.

        Returns
        -------
        t.Tensor

        """
        return self.forward(inputs)

    @abc.abstractmethod
    def backward(
        self,
        errors: t.Vector,
        state: TrainingState,
        optimizer: Optimizer,
    ) -> t.Vector:
        """Parameters
        ----------
        errors: t.Vector
            The error of the layer.
        state: TrainingState
            The current training state.
        optimizer: Optimizer
            The optimizer used to update the parameters.

        Returns
        -------
        t.Vector

        """

    @classmethod
    def generate(cls, *args: typing.Any, **kwargs: typing.Any) -> "Layer":
        """Parameters
        ----------
        cls
        args
        kwargs

        Returns
        -------
        Layer

        """
        return cls(*args, **kwargs)

    @property
    def id(self) -> typing.Hashable:
        """Returns
        -------
        Hashable

        """
        try:
            return self.id_val
        except AttributeError:
            self.id_val = uuid.uuid4()
            return self.id_val

    def generate_id(self, id: typing.Hashable | None = None) -> typing.Hashable:
        """Parameters
        ----------
        id: Hashable, default = None

        """
        if id:
            return (self.id, id)
        return self.id


@dataclasses.dataclass
class WeightedLayer(Layer):
    """A layer with weights"""

    weights: t.Array2D
    biases: t.Array1D
    id_val: typing.Hashable | None = dataclasses.field(
        default=None,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        # We don't call super().__init__ because Layer is not a dataclass
        # and we want to avoid issues with dataclass's own init.
        # The property `.id` will handle initialization if _id is None.
        pass

    @classmethod
    def generate(
        cls,
        num_inputs: int,
        num_outputs: int,
        # activation: ActivationFunction = Identity,
    ) -> "Layer":
        """Parameters
        ----------
        cls
        num_inputs: int
        num_outputs: int
        activation: ActivationFunction
        args
        kwargs

        Returns
        -------
        Layer

        """
        mu: float = 2 / num_inputs
        return cls(
            weights=np.random.normal(mu, np.sqrt(mu), (num_inputs, num_outputs)),
            biases=np.zeros((num_outputs,)),
            # activation=activation,
        )
