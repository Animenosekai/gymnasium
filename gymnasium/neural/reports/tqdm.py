"""TQDM reporter"""

try:
    from tqdm.auto import tqdm

    _HAS_TQDM = True
except ImportError:
    # Dummy class for typing
    class tqdm: ...  # type: ignore

    _HAS_TQDM = False

from gymnasium.neural.report import TrainingReport
from gymnasium.neural.states import TrainingState


class TqdmReporter(TrainingReport):
    """A reporter that uses the `tqdm` library to display the training progress."""

    def __init__(self) -> None:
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

    def handshake(self, state: TrainingState) -> None:  # type: ignore
        super().handshake(state)

    def finished_input_validation(self, state: TrainingState) -> None:
        self.epoch_pbar = tqdm(
            total=state.hyper.epochs,
            desc="Total Epochs",
            position=0,
            leave=True,
        )

    def new_epoch(self, state: TrainingState) -> None:
        if self.batch_pbar is not None:
            self.batch_pbar.close()

        num_batches = (
            len(state.sets.training.batches(state.hyper.batch_size))
            if state.sets.training
            else 0
        )
        self.batch_pbar = tqdm(
            total=num_batches,
            desc=f"Epoch {state.epoch}",
            position=1,
            leave=False,
        )

    def new_batch(self, state: TrainingState) -> None:
        if self.batch_pbar is not None:
            if state.pause:
                self.batch_pbar.set_description(f"Epoch {state.epoch} [PAUSED]")
            else:
                self.batch_pbar.set_description(f"Epoch {state.epoch}")
            self.batch_pbar.update(1)

    def new_accuracy(self, state: TrainingState) -> None:
        if self.epoch_pbar is not None:
            loss = state.losses[-1] if state.losses else float("nan")
            acc = state.accuracies[-1] if state.accuracies else float("nan")
            self.epoch_pbar.set_postfix(loss=f"{loss:.4f}", acc=f"{acc*100:.2f}%")
            self.epoch_pbar.update(1)

    def end(self, state: TrainingState) -> None:  # type: ignore
        if self.batch_pbar is not None:
            self.batch_pbar.close()
        if self.epoch_pbar is not None:
            self.epoch_pbar.close()
        super().end(state)
