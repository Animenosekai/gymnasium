"""Console reporter."""

from typing import Any, NoReturn

from gymnasium.neural.report import Report, TrainingReport
from gymnasium.neural.states import State, TrainingState


class ConsoleReport(TrainingReport, Report):
    """A report that outputs to the console."""

    def __init__(self) -> None:
        """Initialize the console report."""
        super().__init__()

    def log(self, state: State, *msgs: Any, **kwargs: Any) -> None:
        """
        Log a message.

        Parameters
        ----------
        state : State
            The current state.
        *msgs : Any
            The messages to log.
        **kwargs : Any
            Additional log parameters.

        """

    def debug(self, state: State, *msgs: Any, **kwargs: Any) -> None:
        """
        Log a debug message.

        Parameters
        ----------
        state : State
            The current state.
        *msgs : Any
            The messages to log.
        **kwargs : Any
            Additional log parameters.

        """
        str(state.id).partition("-")[0]

    def warn(self, state: State, *msgs: Any, **kwargs: Any) -> None:
        """
        Log a warning message.

        Parameters
        ----------
        state : State
            The current state.
        *msgs : Any
            The messages to log.
        **kwargs : Any
            Additional log parameters.

        """
        str(state.id).partition("-")[0]

    def error(
        self,
        state: State,
        error: Exception,
        *msgs: Any,
        **kwargs: Any,
    ) -> NoReturn:
        """
        Log an error message and raise the error.

        Parameters
        ----------
        state : State
            The current state.
        error : Exception
            The error to log and raise.
        *msgs : Any
            The messages to log.
        **kwargs : Any
            Additional log parameters.

        Raises
        ------
        Exception
            The provided error.

        """
        str(state.id).partition("-")[0]
        raise error

    def handshake(self, state: State) -> None:
        """
        Perform a handshake.

        Parameters
        ----------
        state : State
            The current state.

        """
        super().handshake(state)
        self.debug(state, f"🤝 Handshake, starting a {type(state)}")

    def input_validation(self, state: TrainingState) -> None:
        """
        Log input validation.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        self.debug(state, "🔍 Input validation")

    def finished_input_validation(self, state: TrainingState) -> None:
        """
        Log finished input validation.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        self.debug(state, "✅ Finished input validation")

    def new_epoch(self, state: TrainingState) -> None:
        """
        Log a new epoch.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        self.debug(state, f"🔄 Epoch {state.epoch}/{state.hyper.epochs}")

    def new_batch(self, state: TrainingState) -> None:
        """
        Log a new batch.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        self.debug(
            state,
            f"🔄 Epoch {state.epoch}, Batch {state.batch}/{len(state.sets.training) // state.hyper.batch_size}",
            end="\r",
        )

    def calculating_loss(self, state: TrainingState) -> None:
        """
        Log calculating loss.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        self.debug(state, "")
        self.debug(state, "📊 Calculating loss")

    def new_loss(self, state: TrainingState) -> None:
        """
        Log a new loss.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        self.debug(state, f"📉 Calculated loss: {state.losses[-1]}")

    def calculating_accuracy(self, state: TrainingState) -> None:
        """
        Log calculating accuracy.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        self.debug(state, "📊 Calculating accuracy")

    def new_accuracy(self, state: TrainingState) -> None:
        """
        Log a new accuracy.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        self.debug(state, f"📈 Calculated accuracy: {state.accuracies[-1]}")
