from gymnasium import np
from gymnasium import typed as t
from gymnasium.neural.loss import Loss
from gymnasium.neural.utils.softmax import softmax


class CrossEntropyLoss(Loss):
    def compute(self, predicted, expected):
        """
        Parameters
        ----------
        self
        predicted
        expected
        """
        batch_size, _ = predicted.shape
        predicted = softmax(predicted, axis=1)
        return -1 / batch_size * np.sum(np.log(predicted + t.EPSILON) * expected)

    def differentiate(self, predicted, expected):
        """
        Parameters
        ----------
        self
        predicted
        expected
        """
        predicted = softmax(predicted)
        return predicted - expected
