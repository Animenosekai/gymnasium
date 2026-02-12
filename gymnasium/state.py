"""Represents the current state of an activity session"""

import dataclasses
import typing
import uuid


@dataclasses.dataclass
class State:
    """The current state of the session"""

    id: uuid.UUID = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """After the state is initialized"""
        self.id = uuid.uuid4()

    def __hash__(self) -> int:
        """
        Return the hash of the state based on its unique identifier.

        Returns
        -------
        int
            The hash value.

        """
        return hash(self.id)


StateType = typing.TypeVar("StateType", bound=State)
"The state of an activity session"
