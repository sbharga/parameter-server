# Implements CallOptions and the ConsistencyMode enumeration 
# (sequential, eventual, bounded) to provide a uniform configuration contract 
# across all parts of the coursework.

# Again, this is found in section 5.2 of the coursework specification, and is used to configure the behavior of the parameter server client and server interactions.

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

class ConsistencyMode(str, Enum):
    SEQUENTIAL = "SEQUENTIAL"
    EVENTUAL = "EVENTUAL"
    BOUNDED = "BOUNDED"

@dataclass
class CallOptions:
    deps: list[Any] = field(default_factory=list)  # Accepts Handle or TaskId objects
    iteration: int = 0
    consistency: ConsistencyMode = ConsistencyMode.SEQUENTIAL
    tau: int = 0
    compress: str = "NONE"

# will add data class for different communications for part D

