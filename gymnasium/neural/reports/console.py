from uuid import UUID

from gymnasium.neural.report import Report, SessionType


class ConsoleReport(Report):
    """A report that outputs to the console."""

    def log(self, session: UUID, message: str):
        """
        Parameters
        ----------
        session: UUID
        message: str
        """
        print(f"ℹ️ (gymnasium) Session {session}: {message}")

    def debug(self, session: UUID, message: str):
        """
        Parameters
        ----------
        session: UUID
        message: str
        """
        print(f"🧑\u200d💻 (gymnasium) Session {session}: {message}")

    def warn(self, session: UUID, message: str):
        """
        Parameters
        ----------
        session: UUID
        message: str
        """
        print(f"⚠️ (gymnasium) Session {session}: {message}")

    def error(self, session: UUID, error: Exception):
        """
        Parameters
        ----------
        session: UUID
        error: Exception
        """
        print(f"❌ (gymnasium) Session {session}: {error}")

    def handshake(self, session: UUID, session_type: SessionType):
        """
        Parameters
        ----------
        session: UUID
        session_type: SessionType
        """
        print(f"🤝 (gymnasium) Handshake from {session}, starting a {session_type}")

    def input_validation(self, session: UUID):
        """
        Parameters
        ----------
        session: UUID
        """
        self.log(session, "Validating input")

    def finished_input_validation(self, session: UUID):
        """
        Parameters
        ----------
        session: UUID
        """
        self.log(session, "Finished validating input")

