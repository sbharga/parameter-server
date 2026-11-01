"""Result types returned by the store: ``Values`` (pull) and ``Ack`` (push).

Coursework reference (section 5.2)::

    struct Values { keys: Key[]; data: float64[]; width: uint32 }   # len(data) = len(keys)*width
    Task.wait -> pull: Values ; push: Ack{ clock }
    type Clock = map<WorkerId, uint64>                              # vector timestamp

``clock`` here is the store's vector timestamp: for each worker, how many of
its pushes have been applied.  Part A just reports it; Part C uses it to decide
whether a consistency dependency is satisfied, and Part F uses it to work out
what to re-send after a failure.
"""

from dataclasses import dataclass, field
from parameter_server.exceptions import ParameterServerError
from parameter_server.models.task_id import TaskId

# values will be the container that carries weights back from server to the client. 
# It will contain the keys, the flat float data, the width of the vectors, and the vector clocks for each key.

# In Section 5.2, its defined as struct Values { keys: Key[]; data: float64[]; width: uint32 } 


# data is just one long flat array of numbers (weights). there has to be a way to know how many numbers belong to each key, so we have the width field.
# len(data)=len(keys)*width

@dataclass(frozen=True)
class Values:
    """Weights returned by a ``pull``.

    Layout is *flat and positional*: the row for ``keys[i]`` is
    ``data[i*width : (i+1)*width]``.  Flat storage keeps messages compact and
    matches the spec's ``len(data) = len(keys) * width``.

    The dataclass is frozen (you cannot rebind fields) but the lists inside are
    ordinary lists; the store always hands out *copies* so callers cannot
    corrupt server state through them.
    """

    keys: list[int] # list of keys
    data: list[float] # flat list of numbers containing all the actual weight values
    width: int = 1 # how many numbers belong to each key
    clock: dict[int, int] = field(default_factory=dict) # for later use

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ParameterServerError(f"Width must be positive, got {self.width}")
        if not self.data:
            raise ParameterServerError("Data cannot be empty")
        if not self.keys:
            raise ParameterServerError("Keys cannot be empty")
        # core rule - the length of the data array must equal the number of keys multiplied by the width of each vector.
        expected_length = len(self.keys) * self.width # example: if there are 3 keys and width is 2, then data should have 6 elements. if there are 4 keys and width is 3, then data should have 12 elements.
        if len(self.data) != expected_length:
            raise ParameterServerError(
                f"Data length {len(self.data)} does not match expected length {expected_length} "
                f"for {len(self.keys)} keys with width {self.width}"
            )

    
    def __len__(self) -> int:
        """Return the number of keys in this Values payload."""
        return len(self.keys)

    # Return the row of data corresponding to the key at the given index.
    def row(self, index: int) -> list[float]:
        """Return the row of data corresponding to the key at the given index."""
        if index < 0 or index >= len(self.keys):
            raise ParameterServerError(f"Index {index} is out of bounds for keys of length {len(self.keys)}")
        # example: if width=2, and index=1, then start=2, end=4, so we return data[2:4], which is the second row of data for the second key.
        start = index * self.width
        end = start + self.width
        return self.data[start:end]

    def to_dict(self) -> dict[int, list[float]]:
        """``{key: row}`` convenience view (copies)."""
        w = self.width
        return {k: self.data[i * w : (i + 1) * w] for i, k in enumerate(self.keys)}

    def freshest_iteration(self) -> int: # not sure if needed
            """Return the maximum iteration recorded in the server's clock snapshot.

            Used by the Part B harness (`iterations.csv`) to compute pull staleness:
            staleness = current_iteration - freshest_iteration_seen_in_pull (Section 5.7).
            """
            return max(self.clock.values(), default=0)

@dataclass(frozen=True)
class Ack:
    """Acknowledgement of an applied push.

    ``clock`` is a snapshot of the store's vector timestamp taken *when the
    push was applied* (it already includes this push).

    ``duplicate`` is True when the server recognised the task id as one it had
    already applied and therefore did **not** apply it again, returning the
    original ack instead.  The harness can count these to report retries, and
    the exactly-once tests (X6) can assert on them.
    """
    task_id: TaskId
    clock: dict[int, int] = field(default_factory=dict) # for later use
    duplicate: bool = False  # True if the push was a duplicate (already applied)