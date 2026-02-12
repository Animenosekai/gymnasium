from typing import Any, NoReturn

from gymnasium.neural.report import Report, TrainingReport
from gymnasium.neural.states import State, TrainingState


class ConsoleReport(TrainingReport, Report):
    """
    A report that outputs to the console.

    Raises:
    ------

    Error:
    """

    def __init__(self) -> None:
        """"""
        super().__init__()

    def log(self, state: State, *msgs: Any, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        state: State
        msgs
        kwargs
        message: str
        """
        print(
            f"(gymnasium) ℹ️ Session {str(state.id).partition('-')[0]}:",
            *msgs,
            **kwargs,
        )

    def debug(self, state: State, *msgs: Any, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        state: State
        msgs
        kwargs
        message: str
        """
        session = str(state.id).partition("-")[0]
        print(f"(gymnasium) 💻 Session {session}:", *msgs, **kwargs)

    def warn(self, state: State, *msgs: Any, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        state: State
        msgs
        kwargs
        message: str
        """
        session = str(state.id).partition("-")[0]
        print(f"(gymnasium) ⚠️ Session {session}:", *msgs, **kwargs)

    def error(
        self,
        state: State,
        error: Exception,
        *msgs: Any,
        **kwargs: Any,
    ) -> NoReturn:
        """
        Parameters
        ----------
        state: State
        error: Exception
        msgs
        kwargs

        Raises
        ------
        error
        """
        session = str(state.id).partition("-")[0]
        print(f"(gymnasium) ❌ Session {session}:", *msgs, **kwargs)
        raise error

    def handshake(self, state: State) -> None:
        """
        Parameters
        ----------
        state: State
        session_type: SessionType
        """
        super().handshake(state)
        self.debug(state, f"🤝 Handshake, starting a {type(state)}")

    def input_validation(self, state: TrainingState):
        """
        Parameters
        ----------
        state: TrainingState
        """
        return self.debug(state, "🔍 Input validation")

    def finished_input_validation(self, state: TrainingState):
        """
        Parameters
        ----------
        state: TrainingState
        """
        return self.debug(state, "✅ Finished input validation")

    def new_epoch(self, state: TrainingState) -> None:
        """
        Parameters
        ----------
        state: TrainingState
        """
        self.debug(state, f"🔄 Epoch {state.epoch}/{state.hyper.epochs}")

    def new_batch(self, state: TrainingState) -> None:
        """
        Parameters
        ----------
        state: TrainingState
        """
        self.debug(
            state,
            f"🔄 Epoch {state.epoch}, Batch {state.batch}/{len(state.sets.training) // state.hyper.batch_size}",
            end="\r",
        )

    def calculating_loss(self, state: TrainingState) -> None:
        """
        Parameters
        ----------
        state: TrainingState
        """
        self.debug(state, "")
        self.debug(state, "📊 Calculating loss")

    def new_loss(self, state: TrainingState) -> None:
        """
        Parameters
        ----------
        state: TrainingState
        """
        self.debug(state, f"📉 Calculated loss: {state.losses[-1]}")

    def calculating_accuracy(self, state: TrainingState) -> None:
        """
        Parameters
        ----------
        state: TrainingState
        """
        self.debug(state, "📊 Calculating accuracy")

    def new_accuracy(self, state: TrainingState) -> None:
        """
        Parameters
        ----------
        state: TrainingState
        """
        self.debug(state, f"📈 Calculated accuracy: {state.accuracies[-1]}")
