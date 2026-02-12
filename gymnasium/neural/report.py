"""Reporter base classes and utilities."""

import typing

from gymnasium.neural.states.training import TrainingState
from gymnasium.state import State, StateType


class Report:
    """A collection of methods for reporting progress."""

    def __init__(self) -> None:
        """Initialize a report."""
        self.sessions: list[State] = []

    def log(self, state: State, *msgs: typing.Any, **kwargs: typing.Any) -> None:
        """
        Log a message.

        Parameters
        ----------
        state : State
            The current state.
        *msgs : typing.Any
            The messages to log.
        **kwargs : typing.Any
            Additional keyword arguments.

        """

    def __call__(
        self,
        state: State,
        *msgs: typing.Any,
        **kwargs: typing.Any,
    ) -> typing.Any:
        """
        Log a message (shortcut).

        Parameters
        ----------
        state : State
            The current state.
        *msgs : typing.Any
            The messages to log.
        **kwargs : typing.Any
            Additional keyword arguments.

        Returns
        -------
        typing.Any
            The result of the logging.

        """
        return self.log(state, *msgs, **kwargs)

    def debug(self, state: State, *msgs: typing.Any, **kwargs: typing.Any) -> None:
        """
        Log a debug message.

        Parameters
        ----------
        state : State
            The current state.
        *msgs : typing.Any
            The messages to log.
        **kwargs : typing.Any
            Additional keyword arguments.

        """

    def warn(self, state: State, *msgs: typing.Any, **kwargs: typing.Any) -> None:
        """
        Log a warning message.

        Parameters
        ----------
        state : State
            The current state.
        *msgs : typing.Any
            The messages to log.
        **kwargs : typing.Any
            Additional keyword arguments.

        """

    def error(
        self,
        state: State,
        error: Exception,
        *msgs: typing.Any,
        **kwargs: typing.Any,
    ) -> None:
        """
        Log an error message.

        Parameters
        ----------
        state : State
            The current state.
        error : Exception
            The error that occurred.
        *msgs : typing.Any
            The messages to log.
        **kwargs : typing.Any
            Additional keyword arguments.

        """

    def handshake(self, state: State) -> None:
        """
        Perform a handshake with the reporter.

        Parameters
        ----------
        state : State
            The state to track.

        """
        self.sessions.append(state)

    def end(self, state: State) -> None:
        """
        End the reporting for a state.

        Parameters
        ----------
        state : State
            The state to stop tracking.

        """
        if state in self.sessions:
            self.sessions.remove(state)


class VoidReport(Report):
    """A reporter that does nothing."""

    def __getattr__(self, name: str) -> typing.Callable[..., typing.Any]:
        """
        Return a dummy function for any attribute.

        Parameters
        ----------
        name : str
            The attribute name.

        Returns
        -------
        typing.Callable[..., typing.Any]
            A dummy function.

        """
        return lambda *args, **kwargs: None


P = typing.ParamSpec("P")
R = typing.TypeVar("R", bound=Report)
Reporter = VoidReport | R


def reportable(
    state_type: type[StateType],
) -> typing.Callable[
    [
        typing.Callable[
            typing.Concatenate[typing.Any, StateType, P],
            typing.Any,
        ],
    ],
    typing.Callable[typing.Concatenate[typing.Any, P], typing.Any],
]:
    """
    Decorate a function to make it reportable.

    Parameters
    ----------
    state_type : type[StateType]
        The type of state to create for the reporting.

    Returns
    -------
    typing.Callable
        The decorator.

    """

    def decorator(
        func: typing.Callable[typing.Concatenate[typing.Any, StateType, P], typing.Any],
    ) -> typing.Callable[typing.Concatenate[typing.Any, P], typing.Any]:
        """
        Wrap the function with reporting capabilities.

        Parameters
        ----------
        func : typing.Callable
            The function to wrap.

        Returns
        -------
        typing.Callable
            The wrapped function.

        """

        def wrapper(self: typing.Any, *args: P.args, **kwargs: P.kwargs) -> typing.Any:
            """
            Execute the wrapped function with reporting.

            Parameters
            ----------
            self : typing.Any
                The object instance.
            *args : P.args
                Positional arguments.
            **kwargs : P.kwargs
                Keyword arguments.

            Returns
            -------
            typing.Any
                The result of the wrapped function.

            """
            state = state_type()
            # We assume the last argument or a 'report' kwarg is the reporter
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
    """A reporter specialized for training progress."""

    def input_validation(self, state: TrainingState) -> None:
        """
        Log the start of input validation.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """

    def finished_input_validation(self, state: TrainingState) -> None:
        """
        Log the end of input validation.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """

    def new_epoch(self, state: TrainingState) -> None:
        """
        Log a new epoch.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """

    def new_batch(self, state: TrainingState) -> None:
        """
        Log a new batch.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """

    def new_step(self, state: TrainingState) -> None:
        """
        Log a new step.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """

    def calculating_loss(self, state: TrainingState) -> None:
        """
        Log that loss calculation has started.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """

    def calculating_accuracy(self, state: TrainingState) -> None:
        """
        Log that accuracy calculation has started.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """

    def new_loss(self, state: TrainingState) -> None:
        """
        Log a new loss.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """

    def new_accuracy(self, state: TrainingState) -> None:
        """
        Log a new accuracy.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
