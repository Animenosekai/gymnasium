import abc

from gymnasium import np
from gymnasium import typed as t


class Metric(abc.ABC):
    """A metric for evaluating a model's performance"""

    @abc.abstractmethod
    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        """
        Compute the metric.

        Parameters
        ----------
        predicted: t.Tensor
            The predicted values.
        expected: t.Tensor
            The expected values.

        Returns
        -------
        float
            The metric value.
        """

    def __call__(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        return self.compute(predicted, expected)


class Accuracy(Metric):
    """Computes the accuracy of the model"""

    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        if predicted.ndim == 1:
            predicted = np.atleast_2d(predicted)
        if expected.ndim == 1:
            expected = np.atleast_2d(expected)

        # We assume classification and take the argmax
        p_idx = np.argmax(predicted, axis=1)
        e_idx = np.argmax(expected, axis=1)
        return np.mean(p_idx == e_idx).item()


class Precision(Metric):
    """Computes the macro-averaged precision of the model"""

    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        if predicted.ndim == 1:
            predicted = np.atleast_2d(predicted)
        if expected.ndim == 1:
            expected = np.atleast_2d(expected)

        p_idx = np.argmax(predicted, axis=1)
        e_idx = np.argmax(expected, axis=1)
        classes = np.unique(e_idx)
        precisions = []
        for c in classes:
            tp = np.sum((p_idx == c) & (e_idx == c))
            fp = np.sum((p_idx == c) & (e_idx != c))
            if tp + fp == 0:
                precisions.append(0.0)
            else:
                precisions.append(tp / (tp + fp))
        return np.mean(precisions).item() if precisions else 0.0


class Recall(Metric):
    """Computes the macro-averaged recall of the model"""

    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        if predicted.ndim == 1:
            predicted = np.atleast_2d(predicted)
        if expected.ndim == 1:
            expected = np.atleast_2d(expected)

        p_idx = np.argmax(predicted, axis=1)
        e_idx = np.argmax(expected, axis=1)
        classes = np.unique(e_idx)
        recalls = []
        for c in classes:
            tp = np.sum((p_idx == c) & (e_idx == c))
            fn = np.sum((p_idx != c) & (e_idx == c))
            if tp + fn == 0:
                recalls.append(0.0)
            else:
                recalls.append(tp / (tp + fn))
        return np.mean(recalls).item() if recalls else 0.0
