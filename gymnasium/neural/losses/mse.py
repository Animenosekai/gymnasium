from gymnasium import np
from gymnasium.neural.loss import Loss


class MeanSquareLoss(Loss):
    @classmethod
    def compute(cls, predicted, expected):
        """
        Parameters
        ----------
        cls
        predicted
        expected
        """
        return np.mean(np.power(expected - predicted, 2))

    @classmethod
    def differentiate(cls, predicted, expected):
        """
        Parameters
        ----------
        cls
        predicted
        expected
        """
        return 2 * (predicted - expected) / expected.size


MSE = MeanSquareLoss
