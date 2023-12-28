import enum
import uuid


class SessionType(enum.Enum):
    """The type of session that is being reported."""

    TRAINING = 0
    TESTING = 1
    VALIDATION = 2
    PREDICTION = 3


class Report:
    """The report class is used to report the progress of the network to the user."""

    sessions: dict[uuid.UUID, SessionType]
    "The sessions that are currently running."

    def log(self, session: uuid.UUID, message: str):
        """
        When the network logs a message.

        Parameters
        ----------
        session: UUID
            The session ID of the network.
        message: str
            The message that was logged.
        """
        pass

    def debug(self, session: uuid.UUID, message: str):
        """
        When the network debugs a message.

        Parameters
        ----------
        session: UUID
            The session ID of the network.
        message: str
            The message that was logged.
        """
        pass

    def warn(self, session: uuid.UUID, message: str):
        """
        When the network warns the user.

        Parameters
        ----------
        session: UUID
            The session ID of the network.
        message: str
            The message that was logged.
        """
        pass

    def error(self, session: uuid.UUID, error: Exception):
        """
        When an error occurs.

        Parameters
        ----------
        session: UUID
            The session ID of the network.
        error: Exception
            The error that occurred.
        """
        pass

    def handshake(self, session: uuid.UUID, session_type: SessionType):
        """
        The first contact between the network and the reporter.

        Parameters
        ----------
        session: UUID
            The session ID of the network.
        session_type: SessionType
            The type of session that is being reported.
        """
        self.sessions[session] = session_type

    def input_validation(self, session: uuid.UUID):
        """When the network starts to validate the input."""
        pass

    def finished_input_validation(self, session: uuid.UUID):
        """When the network finishes validating the input."""
        pass

    def sizes(self, session: uuid.UUID):
        """When the network is checking the sizes of the layers."""
        pass

    def done(self, session: uuid.UUID):
        """"""
        pass

    def new_epoch(self, session: uuid.UUID):
        """Start a new epoch."""
        ...

    def new_batch(self, session: uuid.UUID):
        """Start a new batch."""
        ...

    def new_step(self, session: uuid.UUID):
        """Start a new step."""
        ...

