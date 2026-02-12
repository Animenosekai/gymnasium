"""TQDM reporter."""

import math

try:
    from tqdm.auto import tqdm

    _HAS_TQDM = True
except ImportError:
    # Dummy class for typing
    class tqdm:
        """Dummy tqdm class for typing when the library is not installed."""

    _HAS_TQDM = False

from gymnasium.neural.report import TrainingReport
from gymnasium.neural.states.training import TrainingState


class TqdmReporter(TrainingReport):
    """A reporter that uses the `tqdm` library to display the training progress."""

    def __init__(self) -> None:
        """Initialize the Tqdm reporter."""
        super().__init__()
        if not _HAS_TQDM:
            msg = (
                "The `TqdmReporter` requires the `tqdm` library. "
                "You can install it with `pip install gymnasium[tqdm]`."
            )
            raise ImportError(
                msg,
            )
        self.epoch_pbar: tqdm | None = None
        self.batch_pbar: tqdm | None = None

    def handshake(self, state: TrainingState) -> None:
        """
        Perform a handshake.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        super().handshake(state)

    def finished_input_validation(self, state: TrainingState) -> None:
        """
        Log the end of input validation.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        self.epoch_pbar = tqdm(
            total=state.hyper.epochs,
            desc="Total Epochs",
            position=0,
            leave=True,
        )

    def new_epoch(self, state: TrainingState) -> None:
        """
        Log a new epoch.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        if self.batch_pbar is not None:
            self.batch_pbar.close()

        if state.sets.training:
            batch_size = max(int(state.hyper.batch_size), 1)
            num_batches = math.ceil(len(state.sets.training) / batch_size)
        else:
            num_batches = 0
        self.batch_pbar = tqdm(
            total=num_batches,
            desc=f"Epoch {state.epoch}",
            position=1,
            leave=False,
        )

    def new_batch(self, state: TrainingState) -> None:
        """
        Log a new batch.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        if self.batch_pbar is not None:
            if state.pause:
                self.batch_pbar.set_description(f"Epoch {state.epoch} [PAUSED]")
            else:
                self.batch_pbar.set_description(f"Epoch {state.epoch}")
            self.batch_pbar.update(1)

    def new_accuracy(self, state: TrainingState) -> None:
        """
        Log a new accuracy.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        if self.epoch_pbar is not None:
            loss = state.losses[-1] if state.losses else float("nan")
            acc = state.accuracies[-1] if state.accuracies else float("nan")
            self.epoch_pbar.set_postfix(loss=f"{loss:.4f}", acc=f"{acc * 100:.2f}%")
            self.epoch_pbar.update(1)

    def end(self, state: TrainingState) -> None:
        """
        Perform the end operations.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        if self.batch_pbar is not None:
            self.batch_pbar.close()
        if self.epoch_pbar is not None:
            self.epoch_pbar.close()
        super().end(state)
