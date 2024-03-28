"""Defines functions and their derivatives."""
import typing

from gymnasium import np
from gymnasium import typed as t


class Differentiable:
    """
    A differentiable function

    Raises
    ------
    NotImplementedError
    """

    @classmethod
    def compute(cls, x: t.Scalar) -> t.Scalar:
        """
        Computes the activation function for a given input.

        Parameters
        ----------
        cls
        x: t.Scalar
            The input to the function.

        Returns
        -------
        t.Scalar
            The output of the function.

        Raises
        ------
        NotImplementedError
        """
        raise NotImplementedError

    @classmethod
    def compute_vector(cls, x: t.Vector) -> t.Vector:
        """
        Parameters
        ----------
        cls
        x: t.Vector

        Returns
        -------
        t.Vector
        """
        return np.array([cls.compute(el) for el in x])

    # This allows us to call the activation function like a function.
    # Example
    # -------
    # activation = Activation(...)
    # output = activation(inputs)
    __call__ = classmethod(compute)

    @classmethod
    def differentiate(cls, x: t.Vector) -> t.Vector:
        """
        Computes the derivative of the activation function for a given input.

        Parameters
        ----------
        cls
        x: np.ndarray | t.Vector
            The input to the activation function.

        Returns
        -------
        t.Vector
        np.ndarray
            The derivative of the activation function.

        Raises
        ------
        NotImplementedError
        """
        raise NotImplementedError

    @classmethod
    def differentiate_vector(cls, x: t.Vector) -> t.Vector:
        """
        Parameters
        ----------
        cls
        x: t.Vector

        Returns
        -------
        t.Vector
        """
        return np.array([cls.differentiate(el) for el in x])


DifferentiableFunction = typing.Union[Differentiable, typing.Type[Differentiable]]
ActivationFunction = DifferentiableFunction
