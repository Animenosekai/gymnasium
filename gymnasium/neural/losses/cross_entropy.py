from gymnasium import np
from gymnasium.neural.loss import Loss
from gymnasium.neural.utils.softmax import softmax
from gymnasium import typed as t


class CrossEntropyLoss(Loss):
    @classmethod
    def compute(cls, predicted, expected):
        """
        Parameters
        ----------
        cls
        predicted
        expected
        """
        batch_size, _ = predicted.shape
        predicted = softmax(predicted, axis=1)
        return -1 / batch_size * np.sum(np.log(predicted + t.EPSILON) * expected)

    @classmethod
    def differentiate(cls, predicted, expected):
        """
        Parameters
        ----------
        cls
        predicted
        expected
        """
        predicted = softmax(predicted)
        return predicted - expected
