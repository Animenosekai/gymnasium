"""Prediction state representation."""

import dataclasses

from gymnasium.state import State


@dataclasses.dataclass
class PredictionState(State):
    """The current state of a prediction session."""
