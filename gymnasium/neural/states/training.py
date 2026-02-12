import dataclasses

from gymnasium import typed as t
from gymnasium.neural.set import Set
from gymnasium.state import State


@dataclasses.dataclass
class Hyper:
    """The hyperparameters for the training session"""

    # Definition
    batch_size: t.CallableParameter["TrainingState", int] | None = None
    epochs: t.CallableParameter["TrainingState", int] | None = None
    learning_rate: t.CallableParameter["TrainingState", float] | None = None


def constant(value: t.T):
    """
    A constant function.

    Parameters
    ----------
    value: T

    Returns
    -------
    AdaptiveParameter
    """

    def constant_parameter(state: TrainingState) -> t.T:
        """
        The constant function

        Parameters
        ----------
        state: S | StateType | TrainingState

        Returns
        -------
        T
        """
        return value

    return constant_parameter


@dataclasses.dataclass
class HyperProxy:
    """The hyperparameters for the training session"""

    state: "TrainingState"

    @property
    def batch_size(self) -> int:
        """
        The batch size

        Returns
        -------
        int
        """
        if not self.state._hyper.batch_size:
            return 0
        return self.state._hyper.batch_size(self.state)

    def set_batch_size(self, value) -> None:
        """
        Parameters
        ----------
        value
        """
        if not callable(value):
            self.state._hyper.batch_size = constant(value)
        else:
            self.state._hyper.batch_size = value

    @property
    def epochs(self) -> int:
        """
        The number of epochs

        Returns
        -------
        int
        """
        if not self.state._hyper.epochs:
            return 0
        return self.state._hyper.epochs(self.state)

    def set_epochs(self, value) -> None:
        """
        Parameters
        ----------
        value
        """
        if not callable(value):
            self.state._hyper.epochs = constant(value)
        else:
            self.state._hyper.epochs = value

    @property
    def learning_rate(self) -> float:
        """
        The learning rate

        Returns
        -------
        float
        """
        if not self.state._hyper.learning_rate:
            return 0
        return self.state._hyper.learning_rate(self.state)

    def set_learning_rate(self, value) -> None:
        """
        Parameters
        ----------
        value
        """
        if not callable(value):
            self.state._hyper.learning_rate = constant(value)
        else:
            self.state._hyper.learning_rate = value


@dataclasses.dataclass
class TrainingSets:
    training: Set = dataclasses.field(default_factory=Set.empty)
    validation: Set = dataclasses.field(default_factory=Set.empty)


@dataclasses.dataclass
class TrainingState(State):
    """The current state of the training session"""

    _hyper: Hyper = dataclasses.field(default_factory=Hyper)
    sets: TrainingSets = dataclasses.field(default_factory=TrainingSets)
    # Current state
    epoch: int = 0
    batch: int = 0
    losses: list[float] = dataclasses.field(default_factory=list)
    accuracies: list[float] = dataclasses.field(default_factory=list)

    # Controls
    stop: bool = False
    pause: bool = False
    save_path: str | None = None

    @property
    def hyper(self) -> HyperProxy:
        """
        The hyperparameters for the training session

        Returns
        -------
        HyperProxy
        TrainingHyper
        """
        return HyperProxy(self)
