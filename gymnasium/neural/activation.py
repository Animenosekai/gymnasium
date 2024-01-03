"""An activation function for neural networks."""
import functools
import typing

import numpy as np


class Activation:
    """
    An activation function for a neural network.
    Used to calculate the output of a neuron.

    Raises
    ------
    NotImplementedError
    """

    @classmethod
    def activate(cls, x: np.ndarray) -> np.ndarray:
        """
        Computes the activation function for a given input.

        Parameters
        ----------
        cls
        x: np.ndarray
            The input to the activation function.

        Returns
        -------
        np.ndarray
            The output of the activation function.

        Raises
        ------
        NotImplementedError
        """
        raise NotImplementedError

    # This allows us to call the activation function like a function.
    # Example
    # -------
    # activation = Activation(...)
    # output = activation(inputs)
    __call__ = activate

    @classmethod
    def derivative(cls, x: np.ndarray) -> np.ndarray:
        """
        Computes the derivative of the activation function for a given input.

        Parameters
        ----------
        cls
        x: np.ndarray
            The input to the activation function.

        Returns
        -------
        np.ndarray
            The derivative of the activation function.

        Raises
        ------
        NotImplementedError
        """
        raise NotImplementedError


ActivationFunction = typing.Union[Activation, typing.Type[Activation]]


class ElementActivatingProtocol(typing.Protocol):
    def __call__(_, self, x: float) -> float:
        """
        Parameters
        ----------
        _
        x: float

        Returns
        -------
        float
        """
        ...


class VectorActivatingProtocol(typing.Protocol):
    @typing.overload
    def __call__(_, self: Activation, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        _
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        ...

    @typing.overload
    def __call__(_, cls: typing.Type[Activation], x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        _
        cls: type
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        ...

    def __call__(_, *args, **kwargs) -> np.ndarray:
        """
        Parameters
        ----------
        _
        args
        kwargs

        Returns
        -------
        np.ndarray
        """
        ...


def vectorized(func: ElementActivatingProtocol) -> VectorActivatingProtocol:
    """
    A decorator to vectorize a function.

    Parameters
    ----------
    func: ElementActivatingProtocol

    Returns
    -------
    VectorActivatingProtocol
    """
    vector = np.vectorize(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> np.ndarray:
        """
        Vectorize the function.

        Parameters
        ----------
        args
        kwargs

        Returns
        -------
        np.ndarray
        """
        return vector(*args, **kwargs)

    return wrapper

