"""Results returned to clients: Values (pull) and Ack (push).

Their clock maps each worker to the latest iteration it pushed to these keys (C3).
The harness uses it to measure staleness.
"""

from dataclasses import dataclass, field
from parameter_server.exceptions import InvalidArgument, ParameterServerError
from parameter_server.models.task_id import TaskId


@dataclass(frozen=True)
class Values:
    """Pulled weights. data is flat: row i is data[i*width:(i+1)*width], for keys[i]."""

    keys: list[int] # list of keys
    data: list[float] # flat list of numbers containing all the actual weight values
    width: int = 1 # how many numbers belong to each key
    clock: dict[int, int] = field(default_factory=dict) # for later use. Using Vector Clock theory

    def __post_init__(self) -> None:
        """Check width and that data matches len(keys) * width."""

        if self.width <= 0:
            raise InvalidArgument(f"Width must be positive, got {self.width}")

        expected_length = len(self.keys) * self.width
        if len(self.data) != expected_length:
            raise InvalidArgument(
                f"Data length {len(self.data)} does not match expected length "
                f"{expected_length} for {len(self.keys)} keys with width {self.width}"
            )

    
    def __len__(self) -> int:
        """Return the number of keys in this Values payload."""
        return len(self.keys)

    # Return the row of data corresponding to the key at the given index.
    def row(self, index: int) -> list[float]:
        """Return the row of data corresponding to the key at the given index."""
        if index < 0 or index >= len(self.keys):
            raise IndexError(f"Index {index} is out of bounds for keys of length {len(self.keys)}")
        # example: if width=2, and index=1, then start=2, end=4, so we return data[2:4], which is the second row of data for the second key.
        start = index * self.width
        end = start + self.width
        return self.data[start:end]

    def to_dict(self) -> dict[int, list[float]]:
        """``{key: row}`` convenience view (copies)."""
        w = self.width
        return {k: self.data[i * w : (i + 1) * w] for i, k in enumerate(self.keys)}

    def freshest_iteration(self) -> int: # not sure if needed
        """Largest iteration in the clock, or 0 if empty. Not used by the harness."""

        return max(self.clock.values(), default=0)

@dataclass(frozen=True)
class Ack:
    task_id: TaskId
    clock: dict[int, int] = field(default_factory=dict) # for later use. Using Vector Clock theory
    duplicate: bool = False  # True if the push was a duplicate (already applied)
    """Acknowledgment of a push operation."""
    def __post_init__(self) -> None:
        object.__setattr__(self, "clock", dict(self.clock))