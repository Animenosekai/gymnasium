"""Regularization methods for training neural networks."""

from gymnasium.neural.regularization import Regularization, RegularizationMethod

from .disabled import Disabled, NoRegularization, NoRegularizer
from .l1 import L1, L1Regularization, Lasso, LassoRegression
from .l2 import L2, L2Regularization, Ridge, RidgeRegression

__all__ = [
    "L1",
    "L2",
    "Disabled",
    "L1Regularization",
    "L2Regularization",
    "Lasso",
    "LassoRegression",
    "NoRegularization",
    "NoRegularizer",
    "Regularization",
    "RegularizationMethod",
    "Ridge",
    "RidgeRegression",
]
