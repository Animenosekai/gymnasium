"""Defines functions and their derivatives."""

import abc
import typing

from gymnasium import typed as t


class Differentiable(abc.ABC):
    """A differentiable function"""

    @abc.abstractmethod
    def compute(self: "Differentiable", x: t.Tensor) -> t.Tensor:
        """
        Compute the activation function for a given input.

        Parameters
        ----------
        x : t.Tensor
            The input to the function.

        Returns
        -------
        t.Tensor
            The output of the function.

        """

    # This allows us to call the activation function like a function.
    # Example
    # -------
    # activation = Activation(...)
    # output = activation(inputs)

    def __call__(self: "Differentiable", x: t.Tensor) -> t.Tensor:
        """
        Compute the activation function.

        Parameters
        ----------
        x : t.Tensor
            The input to the function.

        Returns
        -------
        t.Tensor
            The output of the function.

        """
        return self.compute(x=x)

    @abc.abstractmethod
    def differentiate(self: "Differentiable", x: t.Tensor) -> t.Tensor:
        """
        Compute the derivative of the activation function for a given input.

        Parameters
        ----------
        x : t.Tensor
            The input to the activation function.

        Returns
        -------
        t.Tensor
            The derivative of the activation function.

        """


DifferentiableFunction: typing.TypeAlias = typing.Union[
    "Differentiable",
    type["Differentiable"],
]
ActivationFunction: typing.TypeAlias = DifferentiableFunction
