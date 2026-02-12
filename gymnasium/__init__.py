from .__info__ import __author__, __copyright__, __license__, __version__
from .neural.layer import Layer
from .neural.network import Network
from .neural.report import ReportHandle, TrainingReport
from .neural.set import Set, SetCollection
from .neural.sets.mnist import load_mnist
from .state import TrainingState, TrainingStats

__all__ = [
    "__author__",
    "__copyright__",
    "__license__",
    "__version__",
    "Layer",
    "Network",
    "ReportHandle",
    "TrainingReport",
    "Set",
    "SetCollection",
    "load_mnist",
    "TrainingState",
    "TrainingStats",
]
