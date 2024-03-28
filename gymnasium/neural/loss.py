# mypy: disable-error-code="override"

from gymnasium import typed as t
from gymnasium.differentiable import Differentiable


class Loss(Differentiable):
    """
    A loss function

    Raises
    ------
    NotImplementedError
    """

    @classmethod
    def compute(cls, predicted: t.Vector, expected: t.Vector) -> t.Scalar:
        """
        Computes the activation function for a given input.

        Parameters
        ----------
        cls
        predicted: t.Vector
        expected: t.Vector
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

    compute_vector = classmethod(compute)
    # This allows us to call the activation function like a function.
    # Example
    # -------
    # activation = Activation(...)
    # output = activation(inputs)
    __call__ = classmethod(compute)

    
    @classmethod
    def differentiate(cls, predicted: t.Vector, expected: t.Vector) -> t.Vector:
        """
        Computes the derivative of the activation function for a given input.

        Parameters
        ----------
        cls
        predicted: t.Vector
        expected: t.Vector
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

    differentiate_vector = classmethod(differentiate)

