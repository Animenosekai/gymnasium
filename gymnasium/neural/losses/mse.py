from gymnasium import np
from gymnasium.neural.loss import Loss


class MeanSquareLoss(Loss):
    def compute(self, predicted, expected):
        """
        Parameters
        ----------
        predicted
        expected
        """
        return np.mean(np.power(expected - predicted, 2))

    def differentiate(self, predicted, expected):
        """
        Parameters
        ----------
        predicted
        expected
        """
        return 2 * (predicted - expected) / expected.size


MSE = MeanSquareLoss
