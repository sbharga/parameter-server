"""``ServerCore``: the single-node parameter server engine (Part A).

It joins the ``WeightStore`` (what the weights are) to the ``TaskScheduler``
(when an operation may run), and owns push idempotence.

Coursework references
---------------------
A1   push / pull are asynchronous: both return a ``TaskRecord`` at once.
A3   dependencies are passed straight to the scheduler.
5.2  push is "Idempotent per TaskId".
5.2  push error INVALID_ARGUMENT (length mismatch) -- raised at submit time.
Fig 8 / F3  a retried push carries the same task id and must not apply twice.

Where errors surface
--------------------
* Malformed requests (bad keys, wrong length, non-finite values, too many keys,
  unknown dependency, reused id) raise ``InvalidArgument`` *from the submit
  call itself*, on the caller's thread.  Nothing is scheduled.
* Failures while running (update rule raised, dependency failed, shutdown)
  are stored in the record and raised by ``wait()``.

Idempotence
-----------
The duplicate check, the store update and recording the ack all happen under
one lock (``_idempotence_lock``), so two copies of the same push can never
both apply.  Submissions of the same push id are also serialised, so a retry
that arrives while the original is still waiting on its dependencies gets the
*original* record back rather than a second task.

* original still pending/running  -> the original record is returned
* original already applied        -> a completed record whose result is the
                                     original ``Ack`` with ``duplicate=True``
* original failed (not applied)   -> the retry is scheduled as a fresh attempt
* same id, different keys         -> ``InvalidArgument``

The table of applied pushes is bounded (``dedup_capacity``, oldest evicted
first).  A retry older than that window would be applied again; at 100,000
entries that is far beyond any retry the harness produces.
"""

from __future__ import annotations

import dataclasses
import threading
from collections import OrderedDict
from typing import Iterable, Sequence

from parameter_server.core.operations import UpdateRule, sgd_update_rule
from parameter_server.exceptions import InvalidArgument
from parameter_server.models.gradient_batch import GradientBatch
from parameter_server.models.keys import KeySpec
from parameter_server.models.task_id import TaskId
from parameter_server.models.values import Ack, Values
from parameter_server.storage.weight_store import WeightStore
from parameter_server.tasks.scheduler import TaskScheduler
from parameter_server.tasks.task import TaskRecord, TaskStatus


@dataclasses.dataclass(frozen=True)
class _AppliedPush:
    ack: Ack
    signature: str  # keys.signature() of the applied push, to catch id reuse


class ServerCore:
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
        """Schedule a read of ``keys``; ``wait()`` on the result returns ``Values``."""
        keys = self._check_keys(keys)
        store = self.store

        def _do_pull() -> Values:
            return store.pull(keys)

        record = TaskRecord(task_id=task_id, fn=_do_pull, deps=tuple(dep_ids))
        return self.scheduler.submit(record)

    # ------------------------------------------------------------------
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
        """Schedule a gradient push; ``wait()`` on the result returns ``Ack``."""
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
        self.shutdown(wait=True)# Connects the weight storage and task scheduler while maintaining an idempotence 
# table for completed pushes and caching key specs for push-pull handle reuse.