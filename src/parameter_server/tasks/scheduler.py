"""``TaskScheduler``: runs tasks on a thread pool once their dependencies complete.

Design
------
* A task is only handed to the pool once *all* its dependencies are COMPLETED,
  so pool threads never block waiting for other tasks.  This rules out the
  classic deadlock where every pool thread waits on a task that is queued
  behind it.
* ``_tasks`` holds every task the scheduler has not finished processing.  When
  a task finishes, ``_on_task_finished`` moves it to ``_finished`` -- a small
  ``TaskId -> TaskStatus`` map -- and drops the scheduler's reference to the
  record.  Pull results (the observer can pull the whole model) and push
  closures are therefore not kept alive by the scheduler.  The client's handle
  still holds the record, so ``wait()`` keeps working.
* Failure cascades use an explicit stack, not recursion: under sequential
  consistency dependency chains grow with every iteration and would hit
  Python's recursion limit.
* One plain ``Lock`` guards all the dictionaries.  Nothing called while holding
  it ever re-enters the scheduler (``executor.submit`` only queues work, and
  ``record.fail`` only sets an Event), so a re-entrant lock is unnecessary.

Invariants (all under ``_lock``)
--------------------------------
* ``tid in _tasks``      <=> submitted and not yet processed as finished.
* ``tid in _pending_deps`` => ``tid in _tasks`` and it has not been dispatched.
* ``tid in _finished``   <=> processed as finished; value is COMPLETED or FAILED.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from parameter_server.exceptions import InvalidArgument, Unavailable
from parameter_server.models.task_id import TaskId
from parameter_server.tasks.task import TaskRecord, TaskStatus


class TaskScheduler:
    def __init__(self, max_workers: int = 8) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise InvalidArgument(f"max_workers must be an int >= 1, got {max_workers!r}")

        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="ps-task"
        )
        self._lock = threading.Lock()
        self._tasks: dict[TaskId, TaskRecord] = {}
        self._finished: dict[TaskId, TaskStatus] = {} # task_id -> COMPLETED or FAILED
        self._pending_deps: dict[TaskId, set[TaskId]] = {}   # task -> deps not yet COMPLETED
        self._dependents: dict[TaskId, list[TaskId]] = {}    # dep  -> tasks waiting on it
        self._closed = False

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------
    def submit(self, record: TaskRecord) -> TaskRecord:
        """Register ``record`` and run it as soon as its dependencies allow.

        Raises (immediately, nothing registered):
            InvalidArgument -- duplicate task id, unknown dependency, self-dependency.
            Unavailable     -- the scheduler has been shut down.

        A dependency that has *already failed* is not an error here: the task
        is accepted and immediately failed with DEPENDENCY_FAILED, which the
        caller sees from ``wait()`` -- the same as if the dependency failed later.

        A task id whose earlier attempt FAILED may be submitted again (a
        corrected retry); an id that is still in flight or COMPLETED may not.
        """
        if not isinstance(record, TaskRecord):
            raise InvalidArgument(f"expected a TaskRecord, got {type(record).__name__}")
        tid = record.task_id

        with self._lock:
            if self._closed:
                raise Unavailable("task scheduler has been shut down")
            existing = self._tasks.get(tid)
            if existing is not None and existing.done():
                # Finished, but its pool thread has not reported back yet.
                # Process it now so a retry of a failed task is not rejected.
                self._process_finished_locked(existing)
            if tid in self._tasks:
                raise InvalidArgument(f"task {tid} is already in flight")
            if self._finished.get(tid) is TaskStatus.COMPLETED:
                raise InvalidArgument(f"task {tid} has already completed")

            # 1. Validate every dependency before touching any state.
            unmet: set[TaskId] = set()
            failed_dep: TaskId | None = None
            for dep in record.deps:
                if dep == tid:
                    raise InvalidArgument(f"task {tid} cannot depend on itself")
                if dep in self._tasks:
                    unmet.add(dep)  # pending or running (or finished but not yet processed)
                elif dep in self._finished:
                    if self._finished[dep] is TaskStatus.FAILED and failed_dep is None:
                        failed_dep = dep
                else:
                    raise InvalidArgument(
                        f"task {tid} depends on unknown task {dep}; dependencies "
                        f"must be handles returned by earlier calls"
                    )

            # 2. Commit.
            self._finished.pop(tid, None)  # forget a FAILED earlier attempt of this id

            if failed_dep is not None:
                record.mark_dependency_failed(failed_dep)
                self._finished[tid] = TaskStatus.FAILED
                return record

            self._tasks[tid] = record
            if unmet:
                self._pending_deps[tid] = unmet
                for dep in unmet:
                    self._dependents.setdefault(dep, []).append(tid)
            else:
                self._dispatch_locked(record) # no unmet dependencies, hand to the pool

        return record

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def _dispatch_locked(self, record: TaskRecord) -> None:
        """Hand a ready task to the pool.  Caller holds ``_lock``."""
        self._executor.submit(self._run, record)

    def _run(self, record: TaskRecord) -> None:
        """Pool-thread body: execute, then let the scheduler react."""
        try:
            record.execute()  # never raises for ordinary exceptions
        finally:
            self._on_task_finished(record)

    def _on_task_finished(self, record: TaskRecord) -> None:
        with self._lock:
            self._process_finished_locked(record)

    def _process_finished_locked(self, record: TaskRecord) -> None:
        """Release a finished task and wake or fail its dependents.  Caller holds ``_lock``.

        Idempotent, and identity-checked: if ``submit`` already processed this
        record (and possibly registered a *new* attempt with the same id), the
        late call from the pool thread does nothing.
        """
        tid = record.task_id
        if self._tasks.get(tid) is not record:
            return
        del self._tasks[tid]
        status = record.status
        self._finished[tid] = status
        children = self._dependents.pop(tid, [])

        if status is TaskStatus.COMPLETED:
            for child in children:
                unmet = self._pending_deps.get(child)
                if unmet is None:
                    continue  # already failed through another dependency
                unmet.discard(tid)
                if not unmet:
                    del self._pending_deps[child]
                    self._dispatch_locked(self._tasks[child])
        else:
            self._cascade_failure_locked(tid, children)

    def _cascade_failure_locked(self, failed_id: TaskId, children: list[TaskId]) -> None:
        """Fail every task that (transitively) waits on ``failed_id``.  Caller holds ``_lock``."""
        stack: list[tuple[TaskId, list[TaskId]]] = [(failed_id, children)]
        while stack:
            parent, kids = stack.pop()
            for child in kids:
                if self._pending_deps.pop(child, None) is None:
                    continue  # already failed via another dependency
                child_record = self._tasks.pop(child)
                child_record.mark_dependency_failed(parent)
                self._finished[child] = TaskStatus.FAILED
                stack.append((child, self._dependents.pop(child, [])))

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------
    def get_task(self, task_id: TaskId) -> TaskRecord | None:
        """The record if the scheduler is still tracking it, else None.

        Finished tasks are released; use ``status_of`` for those.
        """
        with self._lock:
            return self._tasks.get(task_id)

    def status_of(self, task_id: TaskId) -> TaskStatus | None:
        """Current status of any task this scheduler has seen, or None if unknown."""
        with self._lock:
            record = self._tasks.get(task_id)
            if record is not None:
                return record.status
            return self._finished.get(task_id)

    @property
    def in_flight(self) -> int:
        """Tasks submitted and not yet finished (useful in tests)."""
        with self._lock:
            return len(self._tasks)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    def shutdown(self, wait: bool = True) -> None:
        """Stop accepting tasks and fail those still waiting on dependencies.

        Tasks already handed to the pool are allowed to finish (with
        ``wait=True`` this call blocks until they have).  Tasks still waiting
        for dependencies fail with UNAVAILABLE, so no ``wait()`` blocks forever.
        Safe to call more than once.
        """
        with self._lock:
            if not self._closed:
                self._closed = True
                for tid in list(self._pending_deps):
                    record = self._tasks.pop(tid)
                    record.fail(Unavailable(f"task {tid} cancelled: scheduler shut down"))
                    self._finished[tid] = TaskStatus.FAILED
                self._pending_deps.clear()
                self._dependents.clear()
        self._executor.shutdown(wait=wait)

    def __enter__(self) -> "TaskScheduler":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown(wait=True)