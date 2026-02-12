"""Layer base classes and utilities."""

import abc
import dataclasses
import typing
import uuid

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.optimizer import Optimizer
from gymnasium.neural.states.training import TrainingState


class Cache:
    """A cache object for storing intermediate values during forward pass."""

    def __getattribute__(self, name: str) -> typing.Any:
        """
        Get an attribute from the cache.

        Parameters
        ----------
        name : str
            The name of the attribute to get.

        Returns
        -------
        typing.Any
            The value of the attribute.

        Raises
        ------
        AttributeError
            If the attribute is not found.

        """
        data = super().__getattribute__(name)
        if data is None:
            msg = (
                f"Cache has no attribute '{name}'. Did you forget to call `forward`? "
                "Are you asking for the same attribute twice?"
            )
            raise AttributeError(
                msg,
            )
        setattr(self, name, None)
        return data


class Layer(abc.ABC):
    """A layer of neurons in a neural network."""

    def __init__(
        self,
        id: typing.Hashable | None = None,
        *args: typing.Any,
        **kwargs: typing.Any,
    ) -> None:
        """
        Initialize the layer.

        Parameters
        ----------
        id : typing.Hashable | None, default = None
            The unique identifier for the layer.
        *args : typing.Any
            Positional arguments.
        **kwargs : typing.Any
            Keyword arguments.

        """
        super().__init__(*args, **kwargs)
        self.id_val: typing.Hashable = id or uuid.uuid4()

    @abc.abstractmethod
    def forward(self, inputs: t.Tensor) -> t.Tensor:
        """
        Compute the output of the layer.

        Parameters
        ----------
        inputs : t.Tensor
            The input to the layer. Each input is a vector of different features.

        Returns
        -------
        t.Tensor
            The output of the layer.

        """
        raise NotImplementedError

    def __call__(self, inputs: t.Tensor) -> t.Tensor:
        """
        Compute the output of the layer.

        Parameters
        ----------
        inputs : t.Tensor
            The input to the layer.

        Returns
        -------
        t.Tensor
            The output of the layer.

        """
        return self.forward(inputs)

    @abc.abstractmethod
    def backward(
        self,
        errors: t.Vector,
        state: TrainingState,
        optimizer: Optimizer,
    ) -> t.Vector:
        """
        Compute the backward pass of the layer.

        Parameters
        ----------
        errors : t.Vector
            The error of the layer.
        state : TrainingState
            The current training state.
        optimizer : Optimizer
            The optimizer used to update the parameters.

        Returns
        -------
        t.Vector
            The error gradient for the previous layer.

        """

    @classmethod
    def generate(cls, *args: typing.Any, **kwargs: typing.Any) -> "Layer":
        """
        Generate a layer.

        Parameters
        ----------
        *args : typing.Any
            Positional arguments.
        **kwargs : typing.Any
            Keyword arguments.

        Returns
        -------
        Layer
            The generated layer.

        """
        return cls(*args, **kwargs)

    @property
    def id(self) -> typing.Hashable:
        """Return the layer's ID."""
        try:
            return self.id_val
        except AttributeError:
            self.id_val = uuid.uuid4()
            return self.id_val

    def generate_id(self, id: typing.Hashable | None = None) -> typing.Hashable:
        """
        Generate a modified ID.

        Parameters
        ----------
        id : typing.Hashable | None, default = None
            The ID to append to the layer's ID.

        Returns
        -------
        typing.Hashable
            The generated ID.

        """
        if id:
            return (self.id, id)
        return self.id


@dataclasses.dataclass
class WeightedLayer(Layer):
    """A layer with weights."""

    weights: t.Tensor
    biases: t.Vector
    id_val: typing.Hashable | None = dataclasses.field(
        default=None,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Initialize the weighted layer."""
        # We don't call super().__init__ because Layer is not a dataclass
        # and we want to avoid issues with dataclass's own init.
        # The property `.id` will handle initialization if _id is None.

    @classmethod
    def generate(
        cls,
        num_inputs: int,
        num_outputs: int,
    ) -> "Layer":
        """
        Generate a weighted layer.

        Parameters
        ----------
        num_inputs : int
            The number of input features.
        num_outputs : int
            The number of output features.

        Returns
        -------
        Layer
            The generated layer.

        """
        mu: float = 2 / num_inputs
        return cls(
            weights=np.random.normal(mu, np.sqrt(mu), (num_inputs, num_outputs)),
            biases=np.zeros((num_outputs,)),
        )
