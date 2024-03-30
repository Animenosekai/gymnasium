import typing

from gymnasium.neural.loss import Loss

from .cross_entropy import CrossEntropyLoss
from .mse import MeanSquareLoss

LossFunction = typing.Union[Loss, typing.Type[Loss]]

