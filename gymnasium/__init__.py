from .__info__ import __author__, __copyright__, __license__, __version__
from .neural.layer import Layer
from .neural.network import Network
from .neural.report import Report, TrainingReport
from .neural.set import Set
from .neural.sets.mnist import load_mnist
from .neural.states import TrainingState

__all__ = [
    "__author__",
    "__copyright__",
    "__license__",
    "__version__",
    "Layer",
    "Network",
    "Report",
    "TrainingReport",
    "Set",
    "load_mnist",
    "TrainingState",
]
