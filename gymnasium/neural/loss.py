# mypy: disable-error-code="override"
import abc

from gymnasium import typed as t
from gymnasium.differentiable import Differentiable


class Loss(Differentiable, abc.ABC):
    """A loss function"""

    @abc.abstractmethod
    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> t.Tensor:
        """
        Computes the loss.

        Parameters
        ----------
        predicted: t.Tensor
        expected: t.Tensor

        Returns
        -------
        t.Tensor
            The output of the function.
        """

    @abc.abstractmethod
    def differentiate(self, predicted: t.Tensor, expected: t.Tensor) -> t.Tensor:
        """
        Computes the derivative of the loss.

        Parameters
        ----------
        predicted: t.Tensor
        expected: t.Tensor

        Returns
        -------
        t.Tensor
            The derivative of the loss.
        """


LossFunction = Loss
