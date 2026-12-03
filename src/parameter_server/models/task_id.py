"""Task identifiers. (worker_id: uint32, sequence_number: uint64) is unique per task."""

from dataclasses import dataclass
import threading
from parameter_server.exceptions import InvalidArgument, ParameterServerError

MAX_UINT32 = 2**32 - 1
MAX_UINT64 = 2**64 - 1


@dataclass(frozen=True, order=True)
class TaskId:
    """Identifier of one push or pull; the key for dependencies and duplicate detection."""

    worker_id: int
    sequence_number: int

    def __post_init__(self):
        """Check both fields are integers in range."""

        if isinstance(self.worker_id, bool) or not isinstance(self.worker_id, int):
            raise InvalidArgument(
                f"Worker ID must be an integer, got {type(self.worker_id).__name__} ({self.worker_id!r})"
            )
        if isinstance(self.sequence_number, bool) or not isinstance(
            self.sequence_number, int
        ):
            raise InvalidArgument(
                f"Sequence number must be an integer, got {type(self.sequence_number).__name__} ({self.sequence_number!r})"
            )
        if not (0 <= self.worker_id <= MAX_UINT32):
            raise InvalidArgument(
                f"Worker ID {self.worker_id} is out of range [0, {MAX_UINT32}]"
            )
        if not (0 <= self.sequence_number <= MAX_UINT64):
            raise InvalidArgument(
                f"Sequence number {self.sequence_number} is out of range [0, {MAX_UINT64}]"
            )

    def to_tuple(self):

        return (self.worker_id, self.sequence_number)

    @classmethod
    def from_tuple(cls, pair: tuple[int, int]) -> "TaskId":
        worker_id, seq_no = pair
        return cls(worker_id, seq_no)


class TaskIdGenerator:
    """Issues consecutive TaskIds for one worker. Thread-safe."""

    def __init__(self, worker_id: int):
        if not (0 <= worker_id <= MAX_UINT32):
            raise ParameterServerError(
                f"Worker ID {worker_id} is out of range [0, {MAX_UINT32}]"
            )
        self.worker_id = worker_id
        self.sequence_number = 0
        self.lock = threading.Lock()

    def next_id(self) -> TaskId:
        """Return the next unused TaskId."""

        with self.lock:
            if self.sequence_number >= MAX_UINT64:
                raise ParameterServerError(
                    f"Sequence number exceeded maximum value {MAX_UINT64}"
                )
            task_id = TaskId(self.worker_id, self.sequence_number)
            self.sequence_number += 1
            return task_id

    @property
    def last_issued(self) -> int:
        """Last sequence number handed out, or -1 if none."""

        with self.lock:
            return self.sequence_number - 1
