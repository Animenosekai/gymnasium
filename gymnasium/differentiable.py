"""Defines functions and their derivatives."""

import abc
import typing

from gymnasium import typed as t


class Differentiable(abc.ABC):
    """A differentiable function"""

    @abc.abstractmethod
    def compute(self, x: t.Tensor) -> t.Tensor:
        """
        Computes the activation function for a given input.

        Parameters
        ----------
        x: t.Scalar | t.Tensor
            The input to the function.

        Returns
        -------
        t.Tensor
        t.Scalar
            The output of the function.
        """

    # This allows us to call the activation function like a function.
    # Example
    # -------
    # activation = Activation(...)
    # output = activation(inputs)

    def __call__(self, x: t.Tensor) -> t.Tensor:
        """
        Parameters
        ----------
        x: t.Tensor

        Returns
        -------
        t.Tensor
        """
        return self.compute(x=x)

    @abc.abstractmethod
    def differentiate(self, x: t.Tensor) -> t.Tensor:
        """
        Computes the derivative of the activation function for a given input.

        Parameters
        ----------
        x: t.Tensor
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
