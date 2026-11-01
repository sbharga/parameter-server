# Defines the TaskId structure consisting of a worker ID and a 
# monotonic sequence number for task tracking and idempotence. 
# It also provides a thread-safe TaskIdGenerator to produce unique IDs 
# for each worker client instance.

# combines a worker Id and a rising counter so every action in the system has a globally unique TaskId. 
# This is used for idempotence and tracking of tasks in the system.

from dataclasses import dataclass
import threading # for the TaskIdGenerator
from parameter_server.exceptions import ParameterServerError

MAX_UINT32 = 2**32 - 1
MAX_UINT64 = 2**64 - 1


# Section 5.2 rule - Key = uint64, WorkerId = uint32
@dataclass(frozen=True, order=True) # frozen makes it immutable, order allows comparison
class TaskId:
    worker_id: int
    sequence_number: int


    def __post_init__(self): # method called after the dataclass is initialized, checks that the values are within the valid range
        if not (0 <= self.worker_id <= MAX_UINT32):
            raise ParameterServerError(f"Worker ID {self.worker_id} is out of range [0, {MAX_UINT32}]")
        if not (0 <= self.sequence_number <= MAX_UINT64):
            raise ParameterServerError(f"Sequence number {self.sequence_number} is out of range [0, {MAX_UINT64}]")

    def to_tuple(self):
        return (self.worker_id, self.sequence_number)




# A thread-safe generator for creating unique TaskId instances. - creates and returns a new TaskId for the worker, 
# incrementing the sequence number each time. It uses a lock to ensure that even in multi-threaded environments, 
# the sequence number is incremented safely without race conditions.
class TaskIdGenerator:    
    def __init__(self, worker_id: int):
        if not (0 <= worker_id <= MAX_UINT32):
            raise ParameterServerError(f"Worker ID {worker_id} is out of range [0, {MAX_UINT32}]")
        self.worker_id = worker_id
        self.sequence_number = 0
        self.lock = threading.Lock()  # Ensure thread-safe increments

    # Generates the next unique TaskId for this worker, ensuring thread safety and
    def next_id(self) -> TaskId:
        with self.lock:
            if self.sequence_number >= MAX_UINT64:
                raise ParameterServerError(f"Sequence number exceeded maximum value {MAX_UINT64}")
            task_id = TaskId(self.worker_id, self.sequence_number)
            self.sequence_number += 1
            return task_id