"""Rich reporter."""

import threading
import typing

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import (
        Progress,
    )
    from rich.table import Table

    _HAS_RICH = True
except ImportError:
    # We define dummy classes for type hinting if rich is not installed
    class Console:
        """Dummy Console class."""

    class Live:
        """Dummy Live class."""

    class Progress:
        """Dummy Progress class."""

    class Table:
        """Dummy Table class."""

    _HAS_RICH = False

from gymnasium.neural.report import TrainingReport
from gymnasium.neural.states import TrainingState


class RichReporter(TrainingReport):
    """A reporter that uses the `rich` library to display the training progress."""

    def __init__(self, console: Console | None = None) -> None:
        """
        Initialize the rich reporter.

        Parameters
        ----------
        console : Console | None, default = None
            The console to use for reporting.

        """
        super().__init__()
        if not _HAS_RICH:
            msg = (
                "The `RichReporter` requires the `rich` library. "
                "You can install it with `pip install gymnasium[rich]`."
            )
            raise ImportError(
                msg,
            )
        self.console: Console = console or Console()
        self.live: Live | None = None
        self.epoch_progress: Progress | None = None
        self.batch_progress: Progress | None = None
        self.overall_progress: Progress | None = None

        self.epoch_task: typing.Any | None = None
        self.batch_task: typing.Any | None = None
        self._stop_event = threading.Event()

    def _listen_for_keys(self, state: TrainingState) -> None:
        """
        Listen for keyboard input.

        Note: This is basic and might not catch all keys across all OSs,
        but provides a way to interact without heavy dependencies.

        Parameters
        ----------
        state : TrainingState
            The current training state.

        """
        import sys

        self.console.print(
            "[dim]Press 'p' + Enter to Pause, 's' + Enter to Save, 'q' + Enter to Stop[/dim]",
        )
        while not self._stop_event.is_set():
            if state.stop:
                break
            try:
                # Use a small timeout or just block if it's a daemon thread
                line = sys.stdin.readline().strip().lower()
                if line == "p":
                    state.pause = not state.pause
                    self.console.print(
                        f"[bold yellow]Training {'paused' if state.pause else 'resumed'}[/bold yellow]",
                    )
                elif line == "s":
                    state.save_path = "rich_checkpoint.npz"
                    self.console.print(
                        f"[bold cyan]Save requested at {state.save_path}[/bold cyan]",
                    )
                elif line == "q":
                    state.stop = True
                    self.console.print("[bold red]Stop requested[/bold red]")
            except EOFError:
                break

    def handshake(self, state: TrainingState) -> None:
        """
        Perform a handshake.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        super().handshake(state)
        self.console.print(
            Panel(
                "[bold blue]Gymnasium training session started[/bold blue]\n"
                "[dim]Status flags: state.pause, state.stop, state.save_path[/dim]",
            ),
        )

        self.overall_progress = self._create_progress()
        self.epoch_task = self.overall_progress.add_task("Total Epochs", total=0)
        self.batch_task = self.overall_progress.add_task(
            "Current Epoch",
            total=0,
            status="",
        )

        self.live = Live(
            self.overall_progress,
            console=self.console,
            refresh_per_second=10,
        )
        self.live.start()

        # Start keyboard listener
        threading.Thread(
            target=self._listen_for_keys,
            args=(state,),
            daemon=True,
        ).start()

    def input_validation(self, state: TrainingState) -> None:
        """
        Log the start of input validation.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        self.console.print("[yellow]Validating input patterns...[/yellow]")

    def finished_input_validation(self, state: TrainingState) -> None:
        """
        Log the end of input validation.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        self.console.print("[green]Input patterns validated.[/green]")
        if self.overall_progress and self.epoch_task is not None:
            self.overall_progress.update(self.epoch_task, total=state.hyper.epochs)

    def new_epoch(self, state: TrainingState) -> None:
        """
        Log a new epoch.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        if self.overall_progress:
            description = f"Epoch {state.epoch}/{state.hyper.epochs}"
            self.overall_progress.update(
                self.epoch_task,
                completed=state.epoch - 1,
                description=description,
            )

            # Reset batch task for new epoch
            num_batches = (
                len(state.sets.training.batches(state.hyper.batch_size))
                if state.sets.training
                else 0
            )
            self.overall_progress.update(
                self.batch_task,
                total=num_batches,
                completed=0,
                description="Training...",
            )

    def new_batch(self, state: TrainingState) -> None:
        """
        Log a new batch.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        if self.overall_progress and self.batch_task is not None:
            status = ""
            if state.pause:
                status = "PAUSED"
            elif state.stop:
                status = "STOPPING"

            self.overall_progress.update(
                self.batch_task,
                completed=state.batch,
                status=status,
            )

    def new_loss(self, state: TrainingState) -> None:
        """
        Log a new loss.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """

    def new_accuracy(self, state: TrainingState) -> None:
        """
        Log a new accuracy.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        if state.epoch % 1 == 0:  # Report every epoch
            loss = state.losses[-1] if state.losses else float("nan")
            acc = state.accuracies[-1] if state.accuracies else float("nan")

            table = Table(show_header=True, header_style="bold magenta", expand=True)
            table.add_column("Epoch", justify="right")
            table.add_column("Loss", justify="right")
            table.add_column("Accuracy", justify="right")

            table.add_row(
                str(state.epoch),
                f"{loss:.6f}",
                f"{acc * 100:.2f}%",
            )

            if self.live:
                # We stop the live display briefly to print the table, or we could add it to a layout
                # For simplicity, we just print above the progress bars
                self.live.console.print(table)

    def end(self, state: TrainingState) -> None:
        """
        Perform the end operations.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        self._stop_event.set()
        if self.live:
            if self.overall_progress and self.epoch_task is not None:
                self.overall_progress.update(
                    self.epoch_task,
                    completed=state.hyper.epochs,
                    description="Finished",
                )
            self.live.stop()

        super().end(state)
        self.console.print(
            Panel("[bold green]Training session completed successfully[/bold green]"),
        )

        # Summary table
        if state.losses and state.accuracies:
            summary = Table(title="Training Summary")
            summary.add_column("Metric", style="cyan")
            summary.add_column("Initial", justify="right")
            summary.add_column("Final", justify="right")
            summary.add_column("Best", justify="right")

            best_acc = max(state.accuracies)
            min_loss = min(state.losses)

            summary.add_row(
                "Loss",
                f"{state.losses[0]:.6f}",
                f"{state.losses[-1]:.6f}",
                f"{min_loss:.6f}",
            )
            summary.add_row(
                "Accuracy",
                f"{state.accuracies[0]*100:.2f}%",
                f"{state.accuracies[-1]*100:.2f}%",
                f"{best_acc*100:.2f}%",
            )

            self.console.print(summary)
