"""TaskRecord: the future behind one push or pull (asynchronous tasks)."""

from __future__ import annotations

import threading
from enum import Enum
from typing import Any, Callable, Iterable

from parameter_server.exceptions import DependencyFailed, InvalidArgument, Timeout
from parameter_server.models.task_id import TaskId


class TaskStatus(str, Enum):
    """Life-cycle state of a task."""

    PENDING = "PENDING"  # submitted; waiting for deps or for a pool thread
    RUNNING = "RUNNING"  # fn is executing on a pool thread
    COMPLETED = "COMPLETED"  # fn returned; result available
    FAILED = "FAILED"  # fn raised, a dependency failed, or the scheduler shut down

    @property
    def is_final(self) -> bool:
        """True once the status is COMPLETED or FAILED."""

        return self in (TaskStatus.COMPLETED, TaskStatus.FAILED)


class TaskRecord:
    """A unit of asynchronous work plus its completion state."""

    def __init__(
        self,
        task_id: TaskId,
        fn: Callable[[], Any],
        deps: Iterable[TaskId] = (),
    ) -> None:
        if not isinstance(task_id, TaskId):
            raise InvalidArgument(
                f"task_id must be a TaskId, got {type(task_id).__name__}"
            )
        if not callable(fn):
            raise InvalidArgument(f"fn must be callable, got {type(fn).__name__}")
        dep_tuple = tuple(deps)
        for dep in dep_tuple:
            if not isinstance(dep, TaskId):
                raise InvalidArgument(
                    f"dependencies must be TaskIds, got {type(dep).__name__} ({dep!r})"
                )

        self.task_id = task_id
        self.deps: tuple[TaskId, ...] = dep_tuple
        self._fn: Callable[[], Any] | None = fn
        self._status = TaskStatus.PENDING
        self._result: Any = None
        self._error: BaseException | None = None
        self._lock = threading.Lock()
        self._done_event = threading.Event()

    @property
    def status(self) -> TaskStatus:
        with self._lock:
            return self._status

    @property
    def error(self) -> BaseException | None:
        """The stored failure, or None.  Only meaningful once ``done()``."""

        with self._lock:
            return self._error

    def done(self) -> bool:
        """Non-blocking: True once the task is COMPLETED or FAILED (5.2 ``Task.done``)."""

        return self._done_event.is_set()

    def execute(self) -> None:
        """Run ``fn`` on the calling (pool) thread and record the outcome."""

        with self._lock:
            if self._status is not TaskStatus.PENDING:
                return
            self._status = TaskStatus.RUNNING
            fn = self._fn

        try:
            result = fn()  # type: ignore[misc]
        except Exception as exc:  # stored, surfaced to the caller by wait()
            self._finish(TaskStatus.FAILED, result=None, error=exc)
        else:
            self._finish(TaskStatus.COMPLETED, result=result, error=None)

    def fail(self, error: BaseException) -> bool:
        """Fail a task that has not started.  Returns False if it already left PENDING."""

        with self._lock:
            if self._status is not TaskStatus.PENDING:
                return False
            self._set_final_locked(TaskStatus.FAILED, None, error)
        self._done_event.set()
        return True

    def mark_dependency_failed(self, failed_dep_id: TaskId) -> bool:
        """Fail with DEPENDENCY_FAILED without ever running ``fn``."""

        return self.fail(
            DependencyFailed(
                f"task {self.task_id} was not executed because its dependency "
                f"{failed_dep_id} failed"
            )
        )

    def _finish(
        self, status: TaskStatus, result: Any, error: BaseException | None
    ) -> None:
        with self._lock:
            self._set_final_locked(status, result, error)
        self._done_event.set()

    def _set_final_locked(
        self, status: TaskStatus, result: Any, error: BaseException | None
    ) -> None:
        self._status = status
        self._result = result
        self._error = error
        # Drop the closure: for a push it captures the whole gradient batch,
        # and finished records can outlive their usefulness inside a handle.
        self._fn = None

    def wait(self, timeout_ms: int | float | None = None) -> Any:
        """Block until done, then return the result or raise the stored error."""

        timeout_s: float | None
        if timeout_ms is None:
            timeout_s = None
        else:
            if (
                isinstance(timeout_ms, bool)
                or not isinstance(timeout_ms, (int, float))
                or timeout_ms < 0
            ):
                raise InvalidArgument(
                    f"timeout_ms must be a non-negative number or None, got {timeout_ms!r}"
                )
            timeout_s = timeout_ms / 1000.0

        if not self._done_event.wait(timeout_s):
            raise Timeout(
                f"task {self.task_id} did not finish within {timeout_ms} ms "
                f"(status {self.status.value}); it is still running and wait() "
                f"may be called again"
            )

        # The event is set only after _result/_error are written, so no lock needed.
        if self._error is not None:
            raise self._error
        return self._result

    def __repr__(self) -> str:
        return f"TaskRecord(task_id={self.task_id}, status={self.status.value}, deps={list(self.deps)})"
