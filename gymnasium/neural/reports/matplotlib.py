"""Matplotlib reporter."""

import typing

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    _HAS_MPL = True
except ImportError:
    # Dummy classes for typing
    class Figure:
        """Dummy Figure class."""

    class Axes:
        """Dummy Axes class."""

    _HAS_MPL = False

from gymnasium.neural.report import TrainingReport
from gymnasium.neural.states import TrainingState


class MatplotlibReporter(TrainingReport):
    """A reporter that uses `matplotlib` to plot the training progress."""

    def __init__(self, *, interactive: bool = True) -> None:
        """
        Initialize the matplotlib reporter.

        Parameters
        ----------
        interactive : bool, default = True
            Whether to use interactive mode.

        """
        super().__init__()
        if not _HAS_MPL:
            msg = (
                "The `MatplotlibReporter` requires the `matplotlib` library. "
                "You can install it with `pip install gymnasium[matplotlib]`."
            )
            raise ImportError(
                msg,
            )
        self.interactive = interactive
        self.fig: Figure | None = None
        self.ax_loss: Axes | None = None
        self.ax_acc: Axes | None = None

        if self.interactive:
            plt.ion()

    def handshake(self, state: TrainingState) -> None:
        """
        Perform a handshake.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        super().handshake(state)
        self.fig, (self.ax_loss, self.ax_acc) = plt.subplots(1, 2, figsize=(12, 5))
        self.fig.suptitle("Training Progress (P: Pause, S: Save, Q: Stop)")

        self.ax_loss.set_title("Loss")
        self.ax_loss.set_xlabel("Epoch")
        self.ax_loss.set_ylabel("Loss")

        self.ax_acc.set_title("Accuracy")
        self.ax_acc.set_xlabel("Epoch")
        self.ax_acc.set_ylabel("Accuracy")

        # Key press events
        def on_key(event: typing.Any) -> None:
            if event.key == "p":
                state.pause = not state.pause
            elif event.key == "s":
                state.save_path = "matplotlib_checkpoint.npz"
            elif event.key in ("q", "escape"):
                state.stop = True

        self.fig.canvas.mpl_connect("key_press_event", on_key)

        plt.tight_layout()

    def new_accuracy(self, state: TrainingState) -> None:
        """
        Log a new accuracy.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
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

    def end(self, state: TrainingState) -> None:
        """
        Perform the end operations.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        super().end(state)
        if not self.interactive:
            plt.show()
        else:
            plt.ioff()
            plt.show()
