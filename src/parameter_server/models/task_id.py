"""
    type WorkerId = uint32
    type TaskId   = (WorkerId, uint64)   # unique per worker; for idempotence

The id is what makes retries safe: a worker that times out re-sends the *same*
``TaskId``, and the server uses it to recognise (and suppress) a duplicate push
(Figure 8, "retry push(R, g) [task id 17]").  The lecture's "typical mistake"
-- a retry that applies a push twice -- is exactly what this id prevents.
"""

from dataclasses import dataclass
import threading # for the TaskIdGenerator
from parameter_server.exceptions import InvalidArgument, ParameterServerError

MAX_UINT32 = 2**32 - 1
MAX_UINT64 = 2**64 - 1


# Section 5.2 rule - Key = uint64, WorkerId = uint32
@dataclass(frozen=True, order=True) # frozen makes it immutable, order allows comparison
class TaskId:
    """Globally unique, hashable, orderable identifier of one push/pull task.

    ``frozen=True`` makes it usable as a dict key / set member (the scheduler's
    DAG and the server's duplicate-suppression table are both keyed by it).
    ``order=True`` sorts by ``(worker_id, seq_no)`` which gives deterministic
    iteration in tests and logs.
    """

    worker_id: int
    sequence_number: int


    def __post_init__(self): # method called after the dataclass is initialized, checks that the values are within the valid range
        if isinstance(self.worker_id, bool) or not isinstance(self.worker_id, int):
            raise InvalidArgument(f"Worker ID must be an integer, got {type(self.worker_id).__name__} ({self.worker_id!r})")
        if isinstance(self.sequence_number, bool) or not isinstance(self.sequence_number, int):
            raise InvalidArgument(f"Sequence number must be an integer, got {type(self.sequence_number).__name__} ({self.sequence_number!r})")
        if not (0 <= self.worker_id <= MAX_UINT32):
            raise InvalidArgument(f"Worker ID {self.worker_id} is out of range [0, {MAX_UINT32}]")
        if not (0 <= self.sequence_number <= MAX_UINT64):
            raise InvalidArgument(f"Sequence number {self.sequence_number} is out of range [0, {MAX_UINT64}]")

    def to_tuple(self):
        return (self.worker_id, self.sequence_number)

    @classmethod
    def from_tuple(cls, pair: tuple[int, int]) -> "TaskId":
        worker_id, seq_no = pair
        return cls(worker_id, seq_no)




# A thread-safe generator for creating unique TaskId instances. - creates and returns a new TaskId for the worker, 
# incrementing the sequence number each time. It uses a lock to ensure that even in multi-threaded environments, 
# the sequence number is incremented safely without race conditions.
class TaskIdGenerator:
    """Mints consecutive ``TaskId`` s for one worker; thread-safe.

    A worker may issue pushes/pulls from several threads (the pull for
    iteration t+1 overlaps the push for iteration t under bounded delay), so
    ``next_id`` takes a lock.
    """
    def __init__(self, worker_id: int):
        if not (0 <= worker_id <= MAX_UINT32):
            raise ParameterServerError(f"Worker ID {worker_id} is out of range [0, {MAX_UINT32}]")
        self.worker_id = worker_id
        self.sequence_number = 0  
        self.lock = threading.Lock()  # Ensure thread-safe increments

    # Generates the next unique TaskId for this worker, ensuring thread safety and
    def next_id(self) -> TaskId:
        with self.lock: # ensures one thread completes the increment and creation of a TaskId before another thread can enter this block, preventing race conditions.
            if self.sequence_number >= MAX_UINT64:
                raise ParameterServerError(f"Sequence number exceeded maximum value {MAX_UINT64}")
            task_id = TaskId(self.worker_id, self.sequence_number)
            self.sequence_number += 1
            return task_id
        
    @property
    def last_issued(self) -> int:
        """Sequence number most recently handed out (``start - 1`` if none)."""
        with self.lock:
            return self.sequence_number - 1 # Return the last issued sequence number. This is the next sequence number minus one, since the sequence number is incremented after issuing a TaskId.
