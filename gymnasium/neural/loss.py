"""Loss base class."""

import abc

from gymnasium import typed as t
from gymnasium.differentiable import Differentiable


class Loss(Differentiable, abc.ABC):
    """A loss function."""

    @abc.abstractmethod
    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> t.Tensor:
        """
        Compute the loss.

        Parameters
        ----------
        predicted : t.Tensor
            The predicted values.
        expected : t.Tensor
            The expected values.

        Returns
        -------
        t.Tensor
            The computed loss.

        """

    @abc.abstractmethod
    def differentiate(self, predicted: t.Tensor, expected: t.Tensor) -> t.Tensor:
        """
        Compute the derivative of the loss.

        Parameters
        ----------
        predicted : t.Tensor
            The predicted values.
        expected : t.Tensor
            The expected values.

        Returns
        -------
        t.Tensor
            The derivative of the loss.

        """


LossFunction = Loss
