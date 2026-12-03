"""TaskHandle: the client-side view of one asynchronous push or pull."""

import time


class TaskHandle:
    """Future for a submitted task: task_id, keys, done() and wait()."""
    def __init__(self, record, keys, submitted_ns=None):
        self._record = record
        self.task_id = record.task_id
        self.keys = keys
        # When the request was sent (time.perf_counter_ns), so callers can measure latency.
        self.submitted_ns = submitted_ns if submitted_ns is not None else time.perf_counter_ns()

    @property
    def retries(self) -> int:
        """How many times the client re-sent this request after a stale ownership map."""
        return getattr(self._record, "retries", 0)

    # A timeout does not cancel the task, so wait() can be called again.
    def wait(self, timeout_ms=None):
        """Return the result or raise the task's error. A Timeout does not cancel the task."""
        return self._record.wait(timeout_ms)

    def done(self):
        return self._record.done()
