"""Server reporter using FastAPI."""

import asyncio
import tempfile
import threading
import typing
from pathlib import Path

from gymnasium import __version__
from gymnasium.neural.report import TrainingReport
from gymnasium.neural.states.training import TrainingState

try:
    import uvicorn
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse
    from pydantic import BaseModel

    _HAS_SERVER = True
except ImportError:
    # Dummy classes for typing
    class FastAPI:
        """Dummy FastAPI class."""

    class WebSocket:
        """Dummy WebSocket class."""

    class WebSocketDisconnectError(Exception):
        """Dummy WebSocketDisconnect exception."""

    WebSocketDisconnect = WebSocketDisconnectError

    class BaseModel:
        """Dummy BaseModel class."""

    class FileResponse:
        """Dummy FileResponse class."""

    class CORSMiddleware:
        """Dummy CORSMiddleware class."""

    _HAS_SERVER = False

if _HAS_SERVER:

    class TrainingStateModel(BaseModel):
        """Standard model for the training state."""

        epoch: int
        total_epochs: int
        batch: int
        losses: list[float]
        accuracies: list[float]
        status: str
        is_paused: bool
        is_stopped: bool
        learning_rate: float
        batch_size: int

    class ServerInfoModel(BaseModel):
        """Standard model for the server info."""

        version: str
        endpoints: dict[str, str]


class ServerReporter(TrainingReport):
    """A reporter that launches a FastAPI server to display training progress."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """
        Initialize the server reporter.

        Parameters
        ----------
        host : str, default = "127.0.0.1"
            The host address to run the server on.
        port : int, default = 8000
            The port number to run the server on.

        """
        super().__init__()
        if not _HAS_SERVER:
            msg = (
                "The `ServerReporter` requires `fastapi`, `uvicorn`, and `pydantic`. "
                "You can install them with `pip install gymnasium[server]`."
            )
            raise ImportError(
                msg,
            )
        self.host = host
        self.port = port
        self.app = FastAPI(title="Gymnasium Training Server")

        # Add CORS middleware to allow requests from file:// origins
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],  # Allow all origins (including file://)
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        self.state_data: dict[str, typing.Any] = {
            "epoch": 0,
            "total_epochs": 0,
            "batch": 0,
            "losses": [],
            "accuracies": [],
            "status": "initializing",
            "is_paused": False,
            "is_stopped": False,
            "learning_rate": 0.0,
            "batch_size": 0,
        }
        self.training_state: TrainingState | None = None
        self.server_instance: uvicorn.Server | None = None
        self._setup_routes()
        self.server_thread: threading.Thread | None = None

    def _setup_routes(self) -> None:
        """Set up the FastAPI routes."""

        @self.app.get("/", response_model=ServerInfoModel)
        async def read_root() -> ServerInfoModel:
            return ServerInfoModel(
                version=__version__,
                endpoints={
                    "GET /": "Get server information and endpoints",
                    "GET /version": "Get the current version of the framework",
                    "GET /state": "Get the current training state",
                    "GET /download": "Download the latest model checkpoint",
                    "POST /pause": "Pause the training process",
                    "POST /resume": "Resume the training process",
                    "POST /stop": "Gracefully stop the training process",
                    "POST /save": "Trigger a model save/checkpointing",
                    "POST /hyper/learning_rate": "Update the learning rate on the fly",
                    "POST /hyper/batch_size": "Update the batch size on the fly",
                    "POST /hyper/epochs": "Update the total number of epochs",
                    "DELETE /": "Shutdown the training server",
                    "WS /ws": "Real-time WebSocket stream of the training state",
                },
            )

        @self.app.get("/version")
        async def get_version() -> dict[str, str]:
            """Return the current version of the framework."""
            return {"version": __version__}

        @self.app.get("/download")
        async def download_model() -> typing.Any:
            """Save current model weights and return as a download."""
            path_str = "active_model_download.npz"
            if self.training_state:
                # We save to a temporary location to avoid collision
                temp_dir = Path(tempfile.gettempdir())
                path = temp_dir / "gymnasium_checkpoint.npz"
                path_str = str(path)
                # Need to use the Network instance which is in the handshake state usually
                # But state doesn't have network. We can get it from the reportable logic
                # or just have the reporter hold a reference to the network.
                # Since we don't have the network ref here easily, we'll suggest adding it.
                # However, we can use the save_path mechanism we already have.
                self.training_state.save_event.clear()
                self.training_state.save_path = path_str

                # Wait a bit for the background loop to catch it
                await asyncio.to_thread(
                    self.training_state.save_event.wait,
                    5,
                )

            p = Path(path_str)
            if p.exists():  # noqa: ASYNC240
                return FileResponse(
                    p,
                    media_type="application/octet-stream",
                    filename="model_checkpoint.npz",
                )
            return {"error": "No model found or training not started"}

        @self.app.get("/state", response_model=TrainingStateModel)
        async def get_state() -> TrainingStateModel:
            """Return the current training state metrics."""
            return TrainingStateModel(**self.state_data)

        @self.app.post("/pause")
        async def pause_training() -> dict[str, str]:
            """Pause the training process."""
            if self.training_state:
                self.training_state.pause = True
                self.state_data["is_paused"] = True
                return {"message": "Training paused"}
            return {"error": "No training session active"}

        @self.app.post("/resume")
        async def resume_training() -> dict[str, str]:
            """Resume the training process."""
            if self.training_state:
                self.training_state.pause = False
                self.state_data["is_paused"] = False
                return {"message": "Training resumed"}
            return {"error": "No training session active"}

        @self.app.post("/stop")
        async def stop_training() -> dict[str, str]:
            """Stop the training process."""
            if self.training_state:
                self.training_state.stop = True
                self.state_data["is_stopped"] = True
                return {"message": "Training stop requested"}
            return {"error": "No training session active"}

        @self.app.post("/save")
        async def save_network(path: str = "checkpoint.npz") -> dict[str, str]:
            """Request a model save to the specified path."""
            if self.training_state:
                self.training_state.save_path = path
                return {"message": f"Save requested at {path}"}
            return {"error": "No training session active"}

        @self.app.post("/hyper/learning_rate")
        async def set_learning_rate(value: float) -> dict[str, str]:
            """Update the learning rate on the fly."""
            if self.training_state:
                self.training_state.hyper.set_learning_rate(value)
                return {"message": f"Learning rate set to {value}"}
            return {"error": "No training session active"}

        @self.app.post("/hyper/batch_size")
        async def set_batch_size(value: int) -> dict[str, str]:
            """Update the batch size on the fly."""
            if self.training_state:
                self.training_state.hyper.set_batch_size(value)
                return {"message": f"Batch size set to {value}"}
            return {"error": "No training session active"}

        @self.app.post("/hyper/epochs")
        async def set_epochs(value: int) -> dict[str, str]:
            """Set the total number of epochs."""
            if self.training_state:
                self.training_state.hyper.set_epochs(value)
                self.state_data["total_epochs"] = value
                return {"message": f"Total epochs set to {value}"}
            return {"error": "No training session active"}

        @self.app.delete("/", status_code=202)
        async def kill_server() -> dict[str, str]:
            """Shutdown the training server."""
            if self.server_instance:
                self.server_instance.should_exit = True
            return {"message": "Server is shutting down..."}

        @self.app.websocket("/ws")
        async def websocket_state(websocket: WebSocket) -> None:
            """Stream the training state via WebSocket."""
            await websocket.accept()
            last_epoch = -1
            last_batch = -1
            last_paused = False
            last_stopped = False
            try:
                while True:
                    current_epoch = self.state_data["epoch"]
                    current_batch = self.state_data["batch"]
                    current_paused = self.state_data["is_paused"]
                    current_stopped = self.state_data["is_stopped"]

                    if (
                        current_epoch != last_epoch
                        or current_batch != last_batch
                        or current_paused != last_paused
                        or current_stopped != last_stopped
                    ):
                        await websocket.send_json(self.state_data)
                        last_epoch = current_epoch
                        last_batch = current_batch
                        last_paused = current_paused
                        last_stopped = current_stopped

                    await asyncio.sleep(0.1)
            except WebSocketDisconnect:
                pass

    def _run_server(self) -> None:
        """Run the uvicorn server."""
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="error",
        )
        self.server_instance = uvicorn.Server(config)
        self.server_instance.run()

    def handshake(self, state: TrainingState) -> None:
        """
        Initialize the reporter with the training state.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        super().handshake(state)
        self.training_state = state
        self.state_data["status"] = "training"
        self.server_thread = threading.Thread(target=self._run_server, daemon=True)
        self.server_thread.start()

    def finished_input_validation(self, state: TrainingState) -> None:
        """
        Update total epochs after validation.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        self.state_data["total_epochs"] = state.hyper.epochs
        self.state_data["learning_rate"] = state.hyper.learning_rate
        self.state_data["batch_size"] = state.hyper.batch_size

    def new_epoch(self, state: TrainingState) -> None:
        """
        Update epoch and reset batch.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        self.state_data["epoch"] = state.epoch
        self.state_data["batch"] = 0

    def new_batch(self, state: TrainingState) -> None:
        """
        Update batch info and hyperparameters.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        self.state_data["batch"] = state.batch
        self.state_data["learning_rate"] = state.hyper.learning_rate
        self.state_data["batch_size"] = state.hyper.batch_size

    def new_accuracy(self, state: TrainingState) -> None:
        """
        Update metrics.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        self.state_data["losses"] = state.losses
        self.state_data["accuracies"] = state.accuracies

    def end(self, state: TrainingState) -> None:
        """
        Mark training as completed.

        Parameters
        ----------
        state : TrainingState
            The training state.

        """
        self.state_data["status"] = "completed"
        super().end(state)
        # We don't stop the thread so the user can see final results.
        # It will die when the main process exits due to daemon=True.
