"""Errors raised by the client and servers. Each carries a numeric code."""


class ParameterServerError(Exception):
    """Base class for all parameter server errors."""

    code = -1

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.message = message
        if code is not None:  # otherwise keep the subclass's code
            self.code = code

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class InvalidArgument(ParameterServerError):
    """Malformed request, e.g. missing keys or values, or a key not in the ownership map."""

    code = 1


class Timeout(ParameterServerError):
    """The request timed out before the server could respond."""

    code = 2


class NotOwner(ParameterServerError):
    """The request was sent to a server that does not own the requested keys."""

    code = 3


class DependencyFailed(ParameterServerError):
    """A task's dependency failed, so this task was not executed."""

    code = 4


class Unavailable(ParameterServerError):
    """The server is not available, e.g. it has crashed or been killed."""

    code = 5


class StaleMap(ParameterServerError):
    """The ownership map used by the client is out of date."""

    code = 6
