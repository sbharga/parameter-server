"""Core for a single parameter-server node.

ServerCore schedules pulls and pushes, and applies them to the node's WeightStore.
Pushes are tracked by TaskId so retrying one won't apply its update twice.

Bad requests fail when submitted. Errors that occur while a task runs are raised
when the caller waits for it. Applied push IDs are kept up to the configured
capacity; a retry after an ID has been evicted may apply again.
"""

from __future__ import annotations

import dataclasses
import threading
from collections import OrderedDict
from typing import Iterable, Sequence

from parameter_server.core.operations import UpdateRule, sgd_update_rule
from parameter_server.exceptions import InvalidArgument, DependencyFailed
from parameter_server.models.gradient_batch import GradientBatch
from parameter_server.models.keys import KeySpec
from parameter_server.models.task_id import TaskId
from parameter_server.models.values import Ack, Values
from parameter_server.storage.weight_store import WeightStore
from parameter_server.tasks.scheduler import TaskScheduler
from parameter_server.tasks.task import TaskRecord, TaskStatus

@dataclasses.dataclass(frozen=True)
class _AppliedPush:
    """What is remembered about an applied push: its Ack and a signature of its keys."""

    ack: Ack
    signature: str  # keys.signature() of the applied push, to catch id reuse


class ServerCore:
    """Single-node parameter server with asynchronous, dependency-ordered push and pull."""

    DEFAULT_DEDUP_CAPACITY = 100_000

    def __init__(
        self,
        width: int = 1,
        learning_rate: float = 0.01,
        default_value: float = 0.0,
        update_rule: UpdateRule = sgd_update_rule,
        max_workers: int = 8,
        dedup_capacity: int = DEFAULT_DEDUP_CAPACITY,
        store: WeightStore | None = None,
    ) -> None:
        if isinstance(dedup_capacity, bool) or not isinstance(dedup_capacity, int) or dedup_capacity < 1:
            raise InvalidArgument(f"dedup_capacity must be an int >= 1, got {dedup_capacity!r}")

        self.store = store if store is not None else WeightStore(
            width=width,
            learning_rate=learning_rate,
            default_value=default_value,
            update_rule=update_rule,
        )
        self.scheduler = TaskScheduler(max_workers=max_workers)

        self._dedup_capacity = dedup_capacity
        # Guards _applied_pushes and _inflight_pushes, and is held across the
        # store update so check-apply-record is atomic.
        self._idempotence_lock = threading.Lock()
        self._applied_pushes: OrderedDict[TaskId, _AppliedPush] = OrderedDict()
        self._inflight_pushes: dict[TaskId, tuple[TaskRecord, str]] = {}
        # Serialises push submissions so two retries of one id cannot both
        # decide "not seen yet" and schedule two tasks.
        self._push_submit_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    @property
    def width(self) -> int:
        return self.store.width

    def register_update_rule(self, rule: UpdateRule) -> None:
        """Replace the server-side update rule (A1).  Applies to pushes run after this call."""
        self.store.set_update_rule(rule)

    # ------------------------------------------------------------------
    # Pull
    # ------------------------------------------------------------------
    def submit_pull(
            self,
            task_id: TaskId,
            keys: KeySpec,
            dep_ids: Iterable[TaskId] = (),
    ) -> TaskRecord:
        """Validate the keys and schedule a pull. wait() on the result returns Values."""

        keys = self._check_keys(keys)
        store = self.store

        def _do_pull() -> Values:
            return store.pull(keys)

        record = TaskRecord(task_id=task_id, fn=_do_pull, deps=tuple(dep_ids))
        return self.scheduler.submit(record)


    # Push
    # ------------------------------------------------------------------
    def submit_push(
        self,
        task_id: TaskId,
        keys: KeySpec,
        values: Sequence[float],
        dep_ids: Iterable[TaskId] = (),
        iteration: int = 0,
    ) -> TaskRecord:
        """Validate the gradient and schedule a push, or answer a retry of one already seen.

        wait() on the result returns an Ack.
        """

        keys = self._check_keys(keys)
        # Builds and validates the payload now: length mismatch, non-finite
        # values and bad iteration all raise InvalidArgument here.
        batch = GradientBatch(
            task_id=task_id,
            keys=keys,
            values=values,
            width=self.store.width,
            iteration=iteration,
        )
        signature = keys.signature()
        deps = tuple(dep_ids)

        with self._push_submit_lock:
            with self._idempotence_lock:
                applied = self._applied_pushes.get(task_id)
                inflight = self._inflight_pushes.get(task_id)

            # Already applied: answer from the table, do not touch the store.
            if applied is not None:
                self._check_same_push(task_id, applied.signature, signature)
                return self._completed_record(
                    task_id, dataclasses.replace(applied.ack, duplicate=True)
                )

            # Already submitted: hand back the original unless it failed.
            if inflight is not None:
                original, original_sig = inflight
                self._check_same_push(task_id, original_sig, signature)
                if not original.done() or original.status is TaskStatus.COMPLETED:
                    return original
                # The earlier attempt failed without applying: retry it.

            record = self._make_push_record(task_id, batch, signature, deps)
            with self._idempotence_lock:
                self._inflight_pushes[task_id] = (record, signature)
            try:
                return self.scheduler.submit(record)
            except BaseException:
                with self._idempotence_lock:
                    if self._inflight_pushes.get(task_id, (None,))[0] is record:
                        del self._inflight_pushes[task_id]
                raise

    def _make_push_record(
        self,
        task_id: TaskId,
        batch: GradientBatch,
        signature: str,
        deps: tuple[TaskId, ...],
    ) -> TaskRecord:
        """Build the task that applies a push and records it, in one critical section."""

        store = self.store
        record: TaskRecord  # bound below; the closure only runs after that

        def _do_push() -> Ack:
            with self._idempotence_lock:
                prior = self._applied_pushes.get(task_id)
                if prior is not None:  # defensive: should be caught at submit
                    return dataclasses.replace(prior.ack, duplicate=True)
                ack = store.push(batch)  # raises -> nothing recorded, retry allowed
                self._remember_applied(task_id, _AppliedPush(ack=ack, signature=signature))
                entry = self._inflight_pushes.get(task_id)
                if entry is not None and entry[0] is record:
                    del self._inflight_pushes[task_id]
                return ack

        record = TaskRecord(task_id=task_id, fn=_do_push, deps=deps)
        return record

    def _remember_applied(self, task_id: TaskId, entry: _AppliedPush) -> None:
        """Record an applied push, evicting the oldest past capacity.  Caller holds the lock."""
        self._applied_pushes[task_id] = entry
        while len(self._applied_pushes) > self._dedup_capacity:
            self._applied_pushes.popitem(last=False)

    @staticmethod
    def _check_same_push(task_id: TaskId, original_sig: str, new_sig: str) -> None:
        """Reject a TaskId reused for different keys."""

        if original_sig != new_sig:
            raise InvalidArgument(
                f"task id {task_id} was already used for a push to different keys; "
                f"a retry must resend the same keys, a new push needs a new task id"
            )

    @staticmethod
    def _completed_record(task_id: TaskId, result: Ack) -> TaskRecord:
        """A record that is already COMPLETED with ``result`` (not tracked by the scheduler)."""
        record = TaskRecord(task_id=task_id, fn=lambda: result)
        record.execute()
        return record

    # ------------------------------------------------------------------
    # Helpers, inspection, lifecycle
    # ------------------------------------------------------------------
    def _check_keys(self, keys: object) -> KeySpec:
        """Run the store's key checks at submission, so a bad request fails at the call, not at wait()."""

        # Same check the store applies when the task runs (type, max size),
        # done here too so a bad request fails at the call, not at wait().
        # Same check the store applies when the task runs (type, max size),
        # done here too so a bad request fails at the call, not at wait().
        return self.store._check_keys(keys)

    def status_of(self, task_id: TaskId) -> TaskStatus | None:
        return self.scheduler.status_of(task_id)

    def applied_push_count(self) -> int:
        """Number of distinct pushes applied (and still in the dedup window)."""
        with self._idempotence_lock:
            return len(self._applied_pushes)

    def shutdown(self, wait: bool = True) -> None:
        """Stop the scheduler.  Tasks waiting on dependencies fail with UNAVAILABLE."""
        self.scheduler.shutdown(wait=wait)

    def __enter__(self) -> "ServerCore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown(wait=True) # Connects the weight storage and task scheduler while maintaining an idempotence

# table for completed pushes and caching key specs for push-pull handle reuse.