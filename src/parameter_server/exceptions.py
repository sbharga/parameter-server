class ParameterServerError(Exception):
    def __init__(self, message: str, code: int = -1):
        super().__init__(message)
        self.message = message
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