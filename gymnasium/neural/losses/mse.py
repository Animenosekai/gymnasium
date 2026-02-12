"""Mean Square Error loss function."""

from gymnasium import np
from gymnasium.neural.loss import Loss


class MeanSquareLoss(Loss):
    """The Mean Square Error loss function."""

    def compute(self, predicted: np.Tensor, expected: np.Tensor) -> np.Tensor:
        """
        Compute the Mean Square Error loss.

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
        return np.mean(np.power(expected - predicted, 2))

    def differentiate(self, predicted: np.Tensor, expected: np.Tensor) -> np.Tensor:
        """
        Compute the derivative of the Mean Square Error loss.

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
        return 2 * (predicted - expected) / expected.size


MSE = MeanSquareLoss
