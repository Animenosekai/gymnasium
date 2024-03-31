"""Defines functions and their derivatives."""
import abc
import typing

from gymnasium import typed as t


class Differentiable(abc.ABC):
    """A differentiable function"""

    @classmethod
    @abc.abstractmethod
    def compute(cls, x: t.Tensor) -> t.Tensor:
        """
        Computes the activation function for a given input.

        Parameters
        ----------
        cls
        x: t.Scalar | t.Tensor
            The input to the function.

        Returns
        -------
        t.Tensor
        t.Scalar
            The output of the function.
        """
        pass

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

    @classmethod
    @abc.abstractmethod
    def differentiate(cls, x: t.Tensor) -> t.Tensor:
        """
        Computes the derivative of the activation function for a given input.

        Parameters
        ----------
        cls
        x: t.Tensor
            The input to the activation function.

        Returns
        -------
        t.Tensor
            The derivative of the activation function.
        """
        pass


DifferentiableFunction = typing.Union[Differentiable, typing.Type[Differentiable]]
ActivationFunction = DifferentiableFunction

