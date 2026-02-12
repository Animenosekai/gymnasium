"""Testing state for neural network training."""

import dataclasses

from gymnasium.state import State


@dataclasses.dataclass
class TestingState(State):
    """State for testing during training."""
