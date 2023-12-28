"""An activation function for neural networks."""
import typing

class Activation:
    """
    An activation function for a neural network.
    Used to calculate the output of a neuron.

    Raises
    ------
    NotImplementedError
    """

    @classmethod
    def activate(cls, x):
        """
        Computes the activation function for a given input.

        Parameters
        ----------
        cls
        x

        Raises
        ------
        NotImplementedError
        """
        raise NotImplementedError

    @classmethod
    def derivative(cls, x):
        """
        Computes the derivative of the activation function for a given input.

        Parameters
        ----------
        cls
        x

        Raises
        ------
        NotImplementedError
        """
        raise NotImplementedError

    __call__ = activate


ActivationFunction = typing.Union[Activation, typing.Type[Activation]]

