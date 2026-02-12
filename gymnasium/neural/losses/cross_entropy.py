"""Cross Entropy loss function."""

from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.loss import Loss
from gymnasium.neural.utils.softmax import softmax


class CrossEntropyLoss(Loss):
    """The Cross Entropy loss function."""

    def compute(self, predicted: np.Tensor, expected: np.Tensor) -> np.Tensor:
        """
        Compute the Cross Entropy loss.

        Parameters
        ----------
        predicted : np.Tensor
            The predicted values.
        expected : np.Tensor
            The expected values.

        Returns
        -------
        np.Tensor
            The computed loss.

        """
        batch_size, _ = predicted.shape
        predicted = softmax(predicted, axis=1)
        return -1 / batch_size * np.sum(np.log(predicted + t.EPSILON) * expected)

    def differentiate(self, predicted: np.Tensor, expected: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the Cross Entropy loss.

        Parameters
        ----------
        predicted : np.Tensor
            The predicted values.
        expected : np.Tensor
            The expected values.

        Returns
        -------
        np.Tensor
            The computed derivatives.

        """
        predicted = softmax(predicted)
        return predicted - expected
