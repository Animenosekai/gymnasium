"""Server reporter using FastAPI"""

import asyncio
import threading
import typing

try:
    import uvicorn
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from pydantic import BaseModel

    _HAS_SERVER = True
except ImportError:
    # Dummy classes for typing
    class FastAPI: ...  # type: ignore

    class WebSocket: ...  # type: ignore

    class WebSocketDisconnect(Exception): ...  # type: ignore

    class BaseModel: ...  # type: ignore

    _HAS_SERVER = False

if _HAS_SERVER:

    class TrainingStateModel(BaseModel):
        """Standard model for the training state"""

        epoch: int
        total_epochs: int
        batch: int
        losses: list[float]
        accuracies: list[float]
        status: str


from gymnasium.neural.report import TrainingReport
from gymnasium.neural.states import TrainingState


class ServerReporter(TrainingReport):
    """A reporter that launches a FastAPI server to display training progress."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        super().__init__()
        if not _HAS_SERVER:
            raise ImportError(
                "The `ServerReporter` requires `fastapi`, `uvicorn`, and `pydantic`. "
                "You can install them with `pip install gymnasium[server]`.",
            )
        self.host = host
        self.port = port
        self.app = FastAPI(title="Gymnasium Training Server")
        self.state_data: dict[str, typing.Any] = {
            "epoch": 0,
            "total_epochs": 0,
            "batch": 0,
            "losses": [],
            "accuracies": [],
            "status": "initializing",
        }
        self.server_instance: uvicorn.Server | None = None
        self._setup_routes()
        self.server_thread: threading.Thread | None = None

    def _setup_routes(self) -> None:
        @self.app.get("/")
        async def read_root() -> dict[str, str]:
            return {"message": "Gymnasium Training Server is running"}

        @self.app.get("/state", response_model=TrainingStateModel)
        async def get_state() -> TrainingStateModel:
            return TrainingStateModel(**self.state_data)

        @self.app.delete("/", status_code=202)
        async def kill_server() -> dict[str, str]:
            if self.server_instance:
                self.server_instance.should_exit = True
            return {"message": "Server is shutting down..."}

        @self.app.websocket("/ws")
        async def websocket_state(websocket: WebSocket) -> None:
            await websocket.accept()
            last_epoch = -1
            last_batch = -1
            try:
                while True:
                    current_epoch = self.state_data["epoch"]
                    current_batch = self.state_data["batch"]

                    if current_epoch != last_epoch or current_batch != last_batch:
                        await websocket.send_json(self.state_data)
                        last_epoch = current_epoch
                        last_batch = current_batch

                    await asyncio.sleep(0.1)
            except WebSocketDisconnect:
                pass

    def _run_server(self) -> None:
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="error",
        )
        self.server_instance = uvicorn.Server(config)
        self.server_instance.run()

    def handshake(self, state: TrainingState) -> None:  # type: ignore
        super().handshake(state)
        self.state_data["status"] = "training"
        self.server_thread = threading.Thread(target=self._run_server, daemon=True)
        self.server_thread.start()
        print(f"Training server started at http://{self.host}:{self.port}")

    def finished_input_validation(self, state: TrainingState) -> None:
        self.state_data["total_epochs"] = state.hyper.epochs

    def new_epoch(self, state: TrainingState) -> None:
        self.state_data["epoch"] = state.epoch
        self.state_data["batch"] = 0

    def new_batch(self, state: TrainingState) -> None:
        self.state_data["batch"] = state.batch

    def new_accuracy(self, state: TrainingState) -> None:
        self.state_data["losses"] = state.losses
        self.state_data["accuracies"] = state.accuracies

    def end(self, state: TrainingState) -> None:  # type: ignore
        self.state_data["status"] = "completed"
        super().end(state)
        print("Training session completed. Server remains active for final inspection.")
        # We don't stop the thread so the user can see final results.
        # It will die when the main process exits due to daemon=True.
