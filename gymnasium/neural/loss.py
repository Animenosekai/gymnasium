# mypy: disable-error-code="override"
import abc

from gymnasium import typed as t
from gymnasium.differentiable import Differentiable


class Loss(Differentiable, abc.ABC):
    """A loss function"""

    @classmethod
    @abc.abstractmethod
    def compute(cls, predicted: t.Tensor, expected: t.Tensor) -> t.Tensor:
        """
        Computes the loss.

        Parameters
        ----------
        cls
        predicted: t.Tensor
        expected: t.Tensor

        Returns
        -------
        t.Tensor
            The output of the function.
        """
        pass

    # This allows us to call the activation function like a function.
    # Example
    # -------
    # activation = Activation(...)
    # output = activation(inputs)

    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> t.Tensor:
        """
        Parameters
        ----------
        predicted: t.Tensor
        expected: t.Tensor

        Returns
        -------
        t.Tensor
        """
        return self.compute(predicted=predicted, expected=expected)

    @classmethod
    @abc.abstractmethod
    def differentiate(cls, predicted: t.Tensor, expected: t.Tensor) -> t.Tensor:
        """
        Computes the derivative of the loss.

        Parameters
        ----------
        cls
        predicted: t.Tensor
        expected: t.Tensor

        Returns
        -------
        t.Tensor
            The derivative of the loss.
        """
        pass

