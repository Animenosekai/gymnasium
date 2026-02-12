"""Website reporter that opens the training dashboard in a browser."""

import webbrowser
from pathlib import Path

from gymnasium.neural.reports.server import ServerReporter
from gymnasium.neural.states.training import TrainingState


class WebsiteReporter(ServerReporter):
    """
    A reporter that runs a server and opens the training dashboard in the default browser.

    This reporter combines the ServerReporter functionality with automatic browser opening.
    It starts a FastAPI server with WebSocket support and opens the training dashboard
    HTML file in the system's default web browser. The dashboard displays real-time
    training metrics and provides controls for managing the training process.

    This is a convenience class that eliminates the need to use both ServerReporter
    and a separate browser-opening mechanism.

    Examples
    --------
    >>> from gymnasium.neural.reports import WebsiteReporter
    >>> network = Network(...)
    >>> network.train(
    ...     X_train, y_train,
    ...     report=WebsiteReporter()
    ... )

    Parameters
    ----------
    host : str, default = "127.0.0.1"
        The host address to run the server on.
    port : int, default = 8000
        The port number to run the server on.
    auto_open : bool, default = True
        Whether to automatically open the browser when training starts.
        If False, the server will run but you'll need to manually open
        the dashboard HTML file.

    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        auto_open: bool = True,
    ) -> None:
        """
        Initialize the website reporter.

        Parameters
        ----------
        host : str, default = "127.0.0.1"
            The host address to run the server on.
        port : int, default = 8000
            The port number to run the server on.
        auto_open : bool, default = True
            Whether to automatically open the browser when training starts.
            If False, you can manually open the dashboard by navigating to the
            HTML file location.

        """
        super().__init__(host=host, port=port)
        self.auto_open = auto_open
        self._opened = False

    def handshake(self, state: TrainingState) -> None:
        """
        Start the server and open the training dashboard in the default browser.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        # Start the server (via ServerReporter.handshake)
        super().handshake(state)

        # Open the browser if requested
        if self.auto_open and not self._opened:
            # Get the path to the HTML dashboard file
            dashboard_path = Path(__file__).parent / "training_dashboard.html"

            if dashboard_path.exists():
                # Open in default browser
                webbrowser.open(f"file://{dashboard_path.absolute()}")
                self._opened = True
            else:
                msg = (
                    f"Training dashboard HTML file not found at {dashboard_path}. "
                    "Please ensure the file exists."
                )
                raise FileNotFoundError(msg)
