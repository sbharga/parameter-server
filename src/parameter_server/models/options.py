# Implements CallOptions and the ConsistencyMode enumeration 
# (sequential, eventual, bounded) to provide a uniform configuration contract 
# across all parts of the coursework.

# Again, this is found in section 5.2 of the coursework specification, and is used to configure the behavior of the parameter server client and server interactions.

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from parameter_server.exceptions import InvalidArgument

class ConsistencyMode(str, Enum):
    SEQUENTIAL = "SEQUENTIAL" # tau = 0
    EVENTUAL = "EVENTUAL" # tau = infinity
    BOUNDED = "BOUNDED" # 0 < ta < inifnity

@dataclass
class CallOptions:
    deps: list[Any] = field(default_factory=list)  # Accepts Handle or TaskId objects
    iteration: int = 0
    consistency: ConsistencyMode = ConsistencyMode.SEQUENTIAL
    tau: int = 0
    compress: str = "NONE"

# will add data class for different communications for part D
    def __post_init__(self) -> None:
        if not isinstance(self.consistency, ConsistencyMode):
            try:
                self.consistency = ConsistencyMode(self.consistency)
            except ValueError:
                raise InvalidArgument(
                    f"Invalid consistency mode: {self.consistency!r}"
                ) from None

