"""Validation state for neural network training."""

import dataclasses

from gymnasium.state import State


@dataclasses.dataclass
class ValidationState(State):
    """State for validation during training."""
