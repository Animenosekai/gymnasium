import typing

from gymnasium.neural.loss import Loss

from .mse import MSE, MeanSquaredError

LossFunction = typing.Union[Loss, typing.Type[Loss]]
__all__ = ["Loss", "LossFunction"]

