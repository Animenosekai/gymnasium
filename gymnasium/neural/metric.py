"""Metrics for model evaluation."""

import abc

from gymnasium import np
from gymnasium import typed as t


class Metric(abc.ABC):
    """A metric for evaluating a model's performance."""

    @abc.abstractmethod
    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        """
        Compute the metric.

        Parameters
        ----------
        predicted : t.Tensor
            The predicted values.
        expected : t.Tensor
            The expected values.

        Returns
        -------
        float
            The metric value.

        """

    def __call__(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        """
        Compute the metric (shortcut).

        Parameters
        ----------
        predicted : t.Tensor
            The predicted values.
        expected : t.Tensor
            The expected values.

        Returns
        -------
        float
            The metric value.

        """
        return self.compute(predicted, expected)


class Accuracy(Metric):
    """Compute the accuracy of the model."""

    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        """
        Compute the accuracy.

        Parameters
        ----------
        predicted : t.Tensor
            The predicted values.
        expected : t.Tensor
            The expected values.

        Returns
        -------
        float
            The accuracy.

        """
        if predicted.ndim == 1:
            predicted = np.atleast_2d(predicted)
        if expected.ndim == 1:
            expected = np.atleast_2d(expected)

        # We assume classification and take the argmax
        p_idx: t.Tensor = np.argmax(predicted, axis=1)
        e_idx: t.Tensor = np.argmax(expected, axis=1)
        return float(np.mean(p_idx == e_idx))


class Precision(Metric):
    """Compute the macro-averaged precision of the model."""

    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        """
        Compute the precision.

        Parameters
        ----------
        predicted : t.Tensor
            The predicted values.
        expected : t.Tensor
            The expected values.

        Returns
        -------
        float
            The precision.

        """
        if predicted.ndim == 1:
            predicted = np.atleast_2d(predicted)
        if expected.ndim == 1:
            expected = np.atleast_2d(expected)

        p_idx: t.Tensor = np.argmax(predicted, axis=1)
        e_idx: t.Tensor = np.argmax(expected, axis=1)
        classes: t.Tensor = np.unique(e_idx)
        precisions: list[float] = []
        for c in classes:
            tp: float = float(np.sum((p_idx == c) & (e_idx == c)))
            fp: float = float(np.sum((p_idx == c) & (e_idx != c)))
            if tp + fp == 0:
                precisions.append(0.0)
            else:
                precisions.append(tp / (tp + fp))
        return float(np.mean(precisions)) if precisions else 0.0


class Recall(Metric):
    """Compute the macro-averaged recall of the model."""

    def compute(self, predicted: t.Tensor, expected: t.Tensor) -> float:
        """
        Compute the recall.

        Parameters
        ----------
        predicted : t.Tensor
            The predicted values.
        expected : t.Tensor
            The expected values.

        Returns
        -------
        float
            The recall.

        """
        if predicted.ndim == 1:
            predicted = np.atleast_2d(predicted)
        if expected.ndim == 1:
            expected = np.atleast_2d(expected)

        p_idx: t.Tensor = np.argmax(predicted, axis=1)
        e_idx: t.Tensor = np.argmax(expected, axis=1)
        classes: t.Tensor = np.unique(e_idx)
        recalls: list[float] = []
        for c in classes:
            tp: float = float(np.sum((p_idx == c) & (e_idx == c)))
            fn: float = float(np.sum((p_idx != c) & (e_idx == c)))
            if tp + fn == 0:
                recalls.append(0.0)
            else:
                recalls.append(tp / (tp + fn))
        return float(np.mean(recalls)) if recalls else 0.0
