"""Gymnasium: A simple and straightforward machine learning framework."""

from .__info__ import __author__, __copyright__, __license__, __version__
from .neural.layer import Layer
from .neural.network import Network
from .neural.report import Report, TrainingReport
from .neural.set import Set
from .neural.sets.mnist import load_mnist
from .neural.states import TrainingState

__all__ = [
    "Layer",
    "Network",
    "Report",
    "Set",
    "TrainingReport",
    "TrainingState",
    "__author__",
    "__copyright__",
    "__license__",
    "__version__",
    "load_mnist",
]
