"""Reporters"""

import typing
from typing import Any

from gymnasium.neural.states import State, StateType, TrainingState


class Report:
    """The report class is used to report the progress of the network to the user."""

    sessions: list[State]
    "The sessions that are currently running."

    def __init__(self) -> None:
        """Initializing a report"""
        self.sessions = []

    def log(self, state: State, *msgs: Any, **kwargs: Any) -> None:
        """
        When the network logs a message.

        Parameters
        ----------
        state: State
        msgs
        kwargs
        *msgs: Iterable[str]
            The messages to log.
        """

    def __call__(
        self,
        state: State,
        *msgs: typing.Any,
        **kwargs: typing.Any,
    ) -> typing.Any:
        """
        Alias for `self.log(...)`

        Parameters
        ----------
        state: State
        msgs
        kwargs

        Returns
        -------
        Any
        """
        return self.log(state, *msgs, **kwargs)

    def debug(self, state: State, *msgs: typing.Any, **kwargs: typing.Any) -> None:
        """
        When the network debugs a message.

        Parameters
        ----------
        state: State
        message: str
            The message that was logged.
        """

    def warn(self, state: State, *msgs: typing.Any, **kwargs: typing.Any) -> None:
        """
        When the network warns the user.

        Parameters
        ----------
        state: State
        message: str
            The message that was logged.
        """

    def error(
        self,
        state: State,
        error: Exception,
        *msgs: typing.Any,
        **kwargs: typing.Any,
    ) -> None:
        """
        When an error occurs.

        Parameters
        ----------
        state: State
        error: Exception
            The error that occurred.
        """

    def handshake(self, state: State) -> None:
        """
        The first contact between the network and the reporter.

        Parameters
        ----------
        state: State
        """
        self.sessions.append(state)

    def end(self, state: State) -> None:
        """
        When the network ends.

        Parameters
        ----------
        state: State
        """
        if state in self.sessions:
            self.sessions.remove(state)


class VoidReport(Report):
    """A reporter that does nothing."""

    def __getattr__(self, name: str) -> typing.Callable[..., typing.Any]:
        """
        Parameters
        ----------
        name: str

        Returns
        -------
        Any
        """
        return lambda *args, **kwargs: None


P = typing.ParamSpec("P")
R = typing.TypeVar("R", bound=Report)
Reporter = typing.Union[VoidReport, R]


def reportable(state_type: type[StateType] = State):
    """
    A decorator that makes a high-level function reportable.

    Parameters
    ----------
    state_type: type | typing.Type[State]
        The type of state that the function takes.
    """

    def decorator(
        func: typing.Callable[typing.Concatenate[typing.Any, StateType, P], typing.Any],
    ) -> typing.Callable[typing.Concatenate[typing.Any, P], typing.Any]:
        """
        Parameters
        ----------
        func: (Concatenate) -> NoneType
        """

        def wrapper(self: typing.Any, *args: P.args, **kwargs: P.kwargs) -> typing.Any:
            """
            Parameters
            ----------
            args
            kwargs
            self: Report
            state: State
            """
            state = state_type()
            report: Reporter[Report] = kwargs.get("report", VoidReport())
            report.handshake(state)
            try:
                return func(self, state, *args, **kwargs)
            except Exception as e:
                report.error(state, e)
                raise
            finally:
                report.end(state)

        return wrapper

    return decorator


class TrainingReport(Report):
    def input_validation(self, state: TrainingState) -> None:
        """
        When the network starts to validate the input.

        Parameters
        ----------
        state: State
        """

    def finished_input_validation(self, state: TrainingState) -> None:
        """
        When the network finishes validating the input.

        Parameters
        ----------
        state: State
        """

    def new_epoch(self, state: TrainingState) -> None:
        """
        Start a new epoch.

        Parameters
        ----------
        state: State
        epoch: int
        epochs: int
        session: UUID
        """

    def new_batch(self, state: TrainingState) -> None:
        """
        Start a new batch.

        Parameters
        ----------
        state: State
        start: int
        batch_size: int
        size: int
        session: UUID
        """

    def new_step(self, state: TrainingState) -> None:
        """
        Start a new step.

        Parameters
        ----------
        state: State
        """

    def calculating_loss(self, state: TrainingState) -> None:
        """
        Start a new loss.

        Parameters
        ----------
        state: State
        """

    def calculating_accuracy(self, state: TrainingState) -> None:
        """
        Start a new accuracy.

        Parameters
        ----------
        state: State
        """

    def new_loss(self, state: TrainingState) -> None:
        """
        When the network calculated the loss.

        Parameters
        ----------
        state: State
        """

    def new_accuracy(self, state: TrainingState) -> None:
        """
        When the network calculated the accuracy.

        Parameters
        ----------
        state: State
        """
