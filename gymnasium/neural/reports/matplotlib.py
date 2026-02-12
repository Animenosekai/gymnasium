"""Matplotlib reporter"""

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    _HAS_MPL = True
except ImportError:
    # Dummy classes for typing
    class Figure: ...  # type: ignore

    class Axes: ...  # type: ignore

    _HAS_MPL = False

from gymnasium.neural.report import TrainingReport
from gymnasium.neural.states import TrainingState


class MatplotlibReporter(TrainingReport):
    """A reporter that uses `matplotlib` to plot the training progress."""

    def __init__(self, interactive: bool = True) -> None:
        super().__init__()
        if not _HAS_MPL:
            raise ImportError(
                "The `MatplotlibReporter` requires the `matplotlib` library. "
                "You can install it with `pip install gymnasium[matplotlib]`.",
            )
        self.interactive = interactive
        self.fig: Figure | None = None
        self.ax_loss: Axes | None = None
        self.ax_acc: Axes | None = None

        if self.interactive:
            plt.ion()

    def handshake(self, state: TrainingState) -> None:  # type: ignore
        super().handshake(state)
        self.fig, (self.ax_loss, self.ax_acc) = plt.subplots(1, 2, figsize=(12, 5))
        self.fig.suptitle("Training Progress")

        self.ax_loss.set_title("Loss")
        self.ax_loss.set_xlabel("Epoch")
        self.ax_loss.set_ylabel("Loss")

        self.ax_acc.set_title("Accuracy")
        self.ax_acc.set_xlabel("Epoch")
        self.ax_acc.set_ylabel("Accuracy")

        plt.tight_layout()

    def new_accuracy(self, state: TrainingState) -> None:
        if self.ax_loss and self.ax_acc and state.losses and state.accuracies:
            epochs = list(range(1, len(state.losses) + 1))

            # Clear and replot loss
            self.ax_loss.clear()
            self.ax_loss.set_title("Loss")
            self.ax_loss.set_xlabel("Epoch")
            self.ax_loss.set_ylabel("Loss")
            self.ax_loss.plot(
                epochs,
                state.losses,
                color="red",
                label="Validation Loss",
            )
            self.ax_loss.legend()

            # Clear and replot accuracy
            self.ax_acc.clear()
            self.ax_acc.set_title("Accuracy")
            self.ax_acc.set_xlabel("Epoch")
            self.ax_acc.set_ylabel("Accuracy")
            self.ax_acc.plot(
                epochs,
                state.accuracies,
                color="blue",
                label="Validation Accuracy",
            )
            self.ax_acc.legend()

            if self.interactive:
                plt.draw()
                plt.pause(0.01)

    def end(self, state: TrainingState) -> None:  # type: ignore
        super().end(state)
        if not self.interactive:
            plt.show()
        else:
            plt.ioff()
            plt.show()
