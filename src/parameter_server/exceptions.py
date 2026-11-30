class ParameterServerError(Exception):
    code = -1

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.message = message
        if code is not None:  # otherwise keep the subclass's code
            self.code = code

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class InvalidArgument(ParameterServerError):
    code = 1


class Timeout(ParameterServerError):
    code = 2


class NotOwner(ParameterServerError):
    code = 3


class DependencyFailed(ParameterServerError):
    code = 4


class Unavailable(ParameterServerError):
    code = 5

class StaleMap(ParameterServerError):
    code = 6