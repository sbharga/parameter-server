from enum import Enum

from parameter_server.exceptions import InvalidArgument


class ConsistencyMode(str, Enum):
    SEQUENTIAL = "SEQUENTIAL"
    EVENTUAL = "EVENTUAL"
    BOUNDED = "BOUNDED"

    @classmethod
    def parse(cls, value: "ConsistencyMode | str") -> "ConsistencyMode":
        """Accept a ConsistencyMode or a case-insensitive name such as "bounded"."""
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).upper())
        except ValueError:
            raise InvalidArgument(
                f"invalid consistency mode {value!r}: expected sequential, bounded or eventual"
            ) from None


def required_iteration(iteration: int, consistency: "ConsistencyMode | str", tau: int = 0) -> int:
    """The last iteration every worker must have completed before ``iteration`` may start.

    Returns 0 (or less) when nothing has to be waited for.
    """
    mode = ConsistencyMode.parse(consistency)
    if isinstance(tau, bool) or not isinstance(tau, int) or tau < 0:
        raise InvalidArgument(f"tau must be an integer >= 0, got {tau!r}")
    if mode is ConsistencyMode.EVENTUAL:
        return 0
    if mode is ConsistencyMode.SEQUENTIAL:
        tau = 0
    return iteration - tau - 1
