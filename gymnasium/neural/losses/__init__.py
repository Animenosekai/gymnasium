"""Loss functions for neural networks."""

from gymnasium.neural.loss import Loss

from .cross_entropy import CrossEntropyLoss
from .mse import MeanSquareLoss

LossFunction = Loss | type[Loss]

__all__ = ["CrossEntropyLoss", "Loss", "LossFunction", "MeanSquareLoss"]
